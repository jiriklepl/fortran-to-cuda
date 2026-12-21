"""Finalizers must see device writes on both early return and fallthrough."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

REENTRY = RESIDENT / "reentry"
FINAL = REENTRY / "final.f90"


@pytest.mark.cuda
def test_finalizer_reads_latest_increment(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FINAL,),
        {"main": REENTRY / "main.f90"},
        ("work::step",),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output == "2\n5\n"


def test_local_finalizes_at_return_and_fallthrough(tmp_path):
    report, _ = prepare_sources(tmp_path, (FINAL,), ("work::step",))
    assert [(item["text"], item["access"]) for item in report["audit"]] == [
        ("IF (k == 1) RETURN", "leave"),
        ("END SUBROUTINE", "leave"),
    ]


def prepare_step(tmp_path, action, *, declaration="", extra=""):
    """Run the same increment before the statement under test."""
    source = (
        FINAL.read_text()
        .replace("type(token) :: obj", declaration)
        .replace("    obj%id = k", "")
        .replace("if (k==1) return", action)
        .replace("end module", extra + "end module")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), minimum_nests=1
    )
    return [
        item["text"]
        for item in report["audit"]
        if item["access"] == "leave" and item["procedure"] == "work::step"
    ]


@pytest.mark.parametrize(
    ("transfer", "expected"),
    [
        ("if (k==1) return", "IF (k == 1) RETURN"),
        ("if (k==1) exit named", "IF (k == 1) EXIT named"),
        ("go to 10", "GO TO 10"),
        ("read(*, *, end=10) j", "READ(*, *, END = 10) j"),
    ],
)
def test_block_finalizes_at_transfer_and_end(tmp_path, transfer, expected):
    action = dedent(f"""\
        named: block
          type(token) :: obj
          integer j
          obj%id = k
          {transfer}
        end block named
        10 continue""")
    assert prepare_step(tmp_path, action) == [expected, "END BLOCK named"]


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("obj = token(k)", "obj = token(k)"),
        ("deallocate(box)", "DEALLOCATE(box)"),
    ],
)
def test_assignment_and_deallocation_finalize_destination(
    tmp_path, action, expected
):
    declaration = dedent("""\
        type(token) :: obj
        type(token), allocatable :: box
        """)
    action = dedent(f"""\
        allocate(box)
        obj%id = k
        {action}""")
    assert prepare_step(tmp_path, action, declaration=declaration) == [
        expected,
        "END SUBROUTINE",
    ]


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("call reset(obj)", "CALL reset(obj)"),
        ("call reset(err=obj)", "CALL reset(err = obj)"),
        ("call inspect(make())", "CALL inspect(make())"),
        ("call inspect(build())", "CALL inspect(build())"),
        ("call inspect(obj)", None),
    ],
)
def test_call_guards_output_and_temporary(tmp_path, action, expected):
    extra = dedent("""\
        subroutine reset(err)
          type(token), intent(out) :: err
          err%id = 0
        end subroutine
        subroutine inspect(x)
          type(token), intent(in) :: x
        end subroutine
        type(token) function build()
          build%id = 1
        end function
        function make() result(x)
          type(token) :: x
          x%id = 1
        end function
        """)
    assert prepare_step(
        tmp_path, action, declaration="type(token), save :: obj", extra=extra
    ) == ([expected] if expected else [])


def test_keyword_named_err_does_not_exit_block(tmp_path):
    action = dedent("""\
        block
          type(token) :: obj
          call inspect(err=k)
        end block""")
    extra = dedent("""\
        subroutine inspect(err)
          integer, intent(in) :: err
        end subroutine
        """)
    assert prepare_step(tmp_path, action, extra=extra) == ["END BLOCK"]


def test_finalizer_reentry_keeps_live_temporary_on_host(tmp_path):
    source = (RESIDENT / "move_alloc/reentry.f90").read_text()
    report, text = prepare_sources(
        tmp_path,
        {
            "work.f90": source.replace(
                "call move_alloc(box, other)", "deallocate(other)"
            )
        },
        ("work::step", "work::increment"),
        minimum_nests=2,
    ).select_source("work.f90")
    assert report["temporaries"] == []
    assert (
        text.index("allocate(old(")
        < text.index("resident%end_epoch()")
        < text.index("deallocate(other)")
        < text.index("deallocate(old)")
    )


@pytest.mark.parametrize("intent", ["in", "out"])
def test_interface_body_finalizes_only_output(tmp_path, intent):
    declaration = dedent(f"""\
        type(token), save :: obj
        interface
          subroutine reset(x)
            import token
            type(token), intent({intent}) :: x
          end subroutine
        end interface
        """)
    source = (
        FINAL.read_text()
        .replace("type(token) :: obj", declaration)
        .replace("if (k==1) return", "call reset(obj)")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=("reset",)
    )
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == (["CALL reset(obj)"] if intent == "out" else [])


def test_label_cannot_skip_handover(tmp_path):
    source = FINAL.read_text().replace(
        "if (k==1) return",
        dedent("""\
            if (k==1) go to 10
            10 return"""),
    )
    with pytest.raises(ValueError, match="label.*Host access"):
        prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))


def test_implicit_local_finalizes_at_return(tmp_path):
    source = (
        FINAL.read_text()
        .replace("implicit none", "")
        .replace("integer, intent(in) :: k", "implicit type(token) (o)")
        .replace("type(token) :: obj", "integer, intent(in) :: k")
        .replace("obj%id = k", "print *, obj%id")
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == [
        "IF (k == 1) RETURN",
        "END SUBROUTINE",
    ]


def test_substring_assignment_keeps_unrelated_arrays_on_device(tmp_path):
    assert (
        prepare_step(
            tmp_path,
            "msg(k)(2:3) = 'ab'",
            declaration="character(len=10) :: msg(2)",
        )
        == []
    )
