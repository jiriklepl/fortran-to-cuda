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
        function make() result(x)
          type(token) :: x
          x%id = 1
        end function
        """)
    assert prepare_step(
        tmp_path, action, declaration="type(token), save :: obj", extra=extra
    ) == [expected]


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
