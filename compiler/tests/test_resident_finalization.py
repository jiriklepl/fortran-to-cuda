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


# A jump that stays in the BLOCK skips one increment of the finalized id.
JUMP_IN_BLOCK = (
    FINAL.read_text()
    .replace("type(token) :: obj\n", "")
    .replace("    obj%id = k\n", "")
    .replace(
        "if (k==1) return",
        dedent("""\
            i = 0
            block
              type(token) :: obj
              obj%id = k
              if (k == 1) go to 10
              obj%id = k + 1
              10 continue
            end block"""),
    )
)


@pytest.mark.cuda
def test_finalizer_reads_increment_after_jump_in_block(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": JUMP_IN_BLOCK},
        {"main": REENTRY / "main.f90"},
        ("work::step",),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output == "2\n6\n"


def test_jump_in_block_leaves_at_end_block(tmp_path):
    report, _ = prepare_sources(
        tmp_path, {"work.f90": JUMP_IN_BLOCK}, ("work::step",)
    )
    assert report["selection"]["entries"] == 1
    assert [
        (item["text"], item["access"])
        for item in report["audit"]
        if item["routine"] == "work::step"
    ] == [("END BLOCK", "leave")]


def test_local_finalizes_at_return_and_fallthrough(tmp_path):
    report, _ = prepare_sources(tmp_path, (FINAL,), ("work::step",))
    assert [(item["text"], item["access"]) for item in report["audit"]] == [
        ("IF (k == 1) RETURN", "leave"),
        ("END SUBROUTINE", "leave"),
    ]


def prepare_step(tmp_path, action, *, declaration="", extra="", types=""):
    """List the statements before which the step leaves the epoch."""
    report = prepare_step_report(
        tmp_path, action, declaration=declaration, extra=extra, types=types
    )
    return list_step_leaves(report)


def list_step_leaves(report):
    """List the statements before which a reported step leaves the epoch."""
    return [
        item["text"]
        for item in report["audit"]
        if item["access"] == "leave" and item["routine"] == "work::step"
    ]


def prepare_step_report(
    tmp_path, action, *, declaration="", extra="", types=""
):
    """
    Prepare a step that runs the same increment before the statement under
    test.

    Nothing reads the loop variable of the increment, wherever the statement may
    branch to.
    """
    source = (
        FINAL.read_text()
        .replace(
            "contains\n  subroutine finish",
            types + "contains\n  subroutine finish",
        )
        .replace("type(token) :: obj", declaration)
        .replace("    obj%id = k", "")
        .replace("if (k==1) return", f"i = 0\n{action}")
        .replace("end module", extra + "end module")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), minimum_nests=1
    )
    return report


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


def write_block_transfer(transfer):
    """Write a finalizing BLOCK inside a construct named outer."""
    return dedent("""\
        outer: if (k > 0) then
        block
          type(token) :: obj
          obj%id = k
        {}
        10 continue
        end block
        end if outer
        20 continue""").format(transfer)


@pytest.mark.parametrize(
    ("transfer", "expected"),
    [
        ("if (k == 1) go to 10", None),
        ("go to (10, 10) k", None),
        ("go to (10, 20) k", "GO TO (10, 20), k"),
        ("if (k - 1) 10, 10, 10", None),
        ("if (k - 1) 10, 20, 10", "IF (k - 1) 10, 20, 10"),
        ("read(*, *, err=10) j", None),
        ("read(*, *, err=20) j", "READ(*, *, ERR = 20) j"),
        (
            dedent("""\
                inner: block
                  if (k == 1) exit inner
                end block inner"""),
            None,
        ),
        (
            dedent("""\
                go to 30
                30 block
                end block"""),
            None,
        ),
        ("if (k == 1) exit outer", "IF (k == 1) EXIT outer"),
    ],
)
def test_block_transfer_leaves_epoch_only_to_outside(
    tmp_path, transfer, expected
):
    leaves = prepare_step(
        tmp_path, write_block_transfer(transfer), declaration="integer :: j"
    )
    assert leaves == ([expected] if expected else []) + ["END BLOCK"]


@pytest.mark.parametrize(
    ("transfer", "leaves"),
    [
        ("exit", False),
        ("cycle", False),
        ("exit inner", False),
        ("exit outer", True),
    ],
)
def test_block_loop_transfer_leaves_epoch_only_to_outside(
    tmp_path, transfer, leaves
):
    loop = dedent(f"""\
        inner: do j = 1, k
          if (j == 2) {transfer}
        end do inner""")
    report = prepare_step_report(
        tmp_path, write_block_transfer(loop), declaration="integer :: j"
    )
    (rejected,) = report["selection"]["rejected"]
    assert (rejected["kind"], rejected["leave"]) == (
        "Block_Nonlabel_Do_Construct",
        leaves,
    )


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
    _, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    ).select_source("work.f90")
    assert (
        text.index("10 continue")
        < text.index("resident%end_epoch()")
        < text.index("return")
    )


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


@pytest.mark.parametrize(
    "declaration",
    [
        "type(token), pointer :: ref",
        dedent("""\
            type(token) :: ref
            pointer :: ref"""),
    ],
)
def test_pointer_exit_does_not_finalize_target(tmp_path, declaration):
    extra = dedent(f"""\
        subroutine check_ref()
          {declaration}
          return
        end subroutine
        """)
    assert prepare_step(tmp_path, "call check_ref()", extra=extra) == []


def test_pointer_result_does_not_finalize_target(tmp_path):
    extra = dedent("""\
        type(token) function get() result(ref)
          pointer :: ref
          type(token), save, target :: saved
          ref => saved
        end function
        """)
    assert (
        prepare_step(
            tmp_path,
            "ref => get()",
            declaration="type(token), pointer :: ref",
            extra=extra,
        )
        == []
    )


@pytest.mark.parametrize("inherited", [True, False])
def test_implicit_output_finalizes_before_call(tmp_path, inherited):
    extra = dedent("""\
        subroutine reset(x)
          implicit type(token) (x)
          intent(out) :: x
          print *, a(1)
          x%id = 0
        end subroutine
        """)
    source = (
        FINAL.read_text()
        .replace("type(token) :: obj", "type(token), save :: obj")
        .replace("integer :: i\n", "")
        .replace(
            "obj%id = k",
            dedent("""\
                obj%id = k
                call advance()
                call reset(obj)
                end subroutine
                subroutine advance()
                integer i"""),
        )
        .replace("if (k==1) return", "")
        .replace("end module", extra + "end module")
    )
    if inherited:
        modules = dedent("""\
            end module
            module work
              use tokens
              implicit type(token) (x)
            contains
              subroutine step(k)""")
        source = (
            source.replace("module work", "module tokens")
            .replace("implicit type(token) (x)", "")
            .replace("subroutine step(k)", modules)
        )
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance"),
        minimum_nests=1,
    )
    assert any(
        item["text"] == "CALL reset(obj)" and item["access"] == "leave"
        for item in report["audit"]
    )


def test_parameterized_destination_finalizes_component(tmp_path):
    box = dedent("""\
        type box(n)
          integer, len :: n
          type(token) :: t
          real :: x(n)
        end type
        contains
          subroutine finish""")
    source = (
        FINAL.read_text()
        .replace("contains\n  subroutine finish", box)
        .replace("type(token) :: obj", "type(box(2)), save :: y, z")
        .replace("obj%id = k", "")
        .replace("if (k==1) return", "y = z")
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == ["y = z"]


@pytest.mark.parametrize(
    ("header", "component", "finalizes"),
    [
        ("type, extends(base) :: probe", "", False),
        ("type, extends(token) :: probe", "", True),
        ("type probe", "type(token) :: t", True),
        ("type probe", "type(token), allocatable :: t", True),
        ("type probe", "type(wrap) :: w", True),
        ("type probe", "type(token), pointer :: t", False),
        ("type probe", "type(probe), allocatable :: next", False),
        ("type probe", "type(chain) :: c", True),
    ],
)
def test_type_finalizes_through_parent_and_components(
    tmp_path, header, component, finalizes
):
    types = dedent(f"""\
        type base
          integer :: n
        end type
        type wrap
          type(token) :: t
        end type
        type chain
          type(chain), allocatable :: next
          type(token) :: t
        end type
        {header}
          {component}
        end type
        """)
    report = prepare_step_report(
        tmp_path,
        "obj = src",
        declaration="type(probe) :: obj, src",
        types=types,
    )
    assert report["selection"]["entries"] == 1
    assert list_step_leaves(report) == (
        ["obj = src", "END SUBROUTINE"] if finalizes else []
    )


PLAIN = dedent("""\
    type base
      integer :: n
    end type
    type, extends(base) :: plain
    end type
    """)


@pytest.mark.parametrize(
    ("dtype", "field", "finalizes"),
    [("plain", "n", False), ("token", "id", True)],
)
def test_block_local_finalizes_only_with_final_binding(
    tmp_path, dtype, field, finalizes
):
    action = dedent(f"""\
        block
          type({dtype}) :: obj
          obj%{field} = k
        end block""")
    assert prepare_step(tmp_path, action, types=PLAIN) == (
        ["END BLOCK"] if finalizes else []
    )


@pytest.mark.parametrize(
    ("dtype", "finalizes"), [("plain", False), ("token", True)]
)
def test_output_argument_finalizes_only_with_final_binding(
    tmp_path, dtype, finalizes
):
    extra = dedent(f"""\
        subroutine reset(x)
          type({dtype}), intent(out) :: x
        end subroutine
        """)
    assert prepare_step(
        tmp_path,
        "call reset(obj)",
        declaration=f"type({dtype}), save :: obj",
        extra=extra,
        types=PLAIN,
    ) == (["CALL reset(obj)"] if finalizes else [])


@pytest.mark.parametrize(
    ("dtype", "field", "finalizes"),
    [("plain", "n", False), ("token", "id", True)],
)
def test_result_finalizes_only_with_final_binding(
    tmp_path, dtype, field, finalizes
):
    # The analysis cannot tell the type of an assignment to the result.
    extra = dedent(f"""\
        type({dtype}) function make()
          call fill(make)
        end function
        subroutine fill(x)
          type({dtype}), intent(inout) :: x
          x%{field} = 1
        end subroutine
        subroutine take(x)
          type({dtype}), intent(in) :: x
        end subroutine
        """)
    assert prepare_step(
        tmp_path, "call take(make())", extra=extra, types=PLAIN
    ) == (["CALL take(make())"] if finalizes else [])


def test_interoperable_pointer_finalizes_nothing(tmp_path):
    source = FINAL.read_text().replace(
        "implicit none", "use iso_c_binding, only: c_ptr\n  implicit none"
    )
    report, _ = prepare_sources(
        tmp_path,
        {
            "work.f90": source.replace(
                "type(token) :: obj", "type(c_ptr) :: p, q"
            )
            .replace("obj%id = k", "")
            .replace("if (k==1) return", "p = q")
        },
        ("work::step",),
    )
    assert report["audit"] == []


def test_unresolved_type_finalizes(tmp_path):
    source = (
        FINAL.read_text()
        .replace("implicit none", "use elsewhere, only: probe\n  implicit none")
        .replace("type(token) :: obj", "type(probe) :: obj, src")
        .replace("obj%id = k", "")
        .replace("if (k==1) return", "obj = src")
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == ["obj = src", "END SUBROUTINE"]


def test_implicit_integer_assignment_keeps_unrelated_arrays_on_device(tmp_path):
    source = (
        FINAL.read_text()
        .replace("implicit none", "")
        .replace("type(token) :: obj", "")
        .replace("obj%id = k", "")
        .replace("if (k==1) return", "j = k")
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))
    assert report["audit"] == []


@pytest.mark.parametrize("register_first", [False, True])
def test_retained_callback_cannot_finalize_with_lent_storage(
    tmp_path, register_first
):
    source = (REENTRY / "retained.f90").read_text()
    if register_first:
        source = source.replace("    call register(touch)\n", "").replace(
            "    n = 8",
            dedent("""\
                call register(touch)
                n = 8"""),
        )
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance"),
        outside_code=("register", "finish"),
        minimum_nests=2,
    )
    assert report["temporaries"] == []
