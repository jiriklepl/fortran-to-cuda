"""Semantic frontend checks independent of dependence analysis and emission."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.analysis import build_execution_plan
from compiler.frontend import discover_file, lower_file
from compiler.frontend.lowering import _Lowerer, _parse_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    CompilationError,
    FileLine,
    If,
    InlinedThroughCall,
    Literal,
    Loop,
    Reference,
    ScalarType,
    Size,
    Unary,
)
from compiler.tests.ir_support import narrow
from compiler.tests.source_paths import STENCILS


def write_source_file(
    tmp_path: Path, routines: str, *, annotated: bool = True
) -> Path:
    """
    Write a file whose module `example` holds `routines`, and return its path.

    The file is:

    ! kernels
    module example
    implicit none
    integer, parameter :: knd = kind(1.0d0)
    contains
    <routines>
    end module example

    `knd` is the kind of a double precision REAL, so `real(knd)` means
    `real(8)`.
    The first line is `! other` when `annotated` is false.
    """
    path = tmp_path / "kernels.f90"
    path.write_text(
        ("! kernels\n" if annotated else "! other\n")
        + dedent("""\
            module example
            implicit none
            integer, parameter :: knd = kind(1.0d0)
            contains
            """)
        + routines
        + "\nend module example\n"
    )
    return path


def write_one_routine(
    specification: str, execution: str, arguments: str = "a,n"
) -> str:
    """
    Write the subroutine `entry` from its declarations and its statements.

    `specification` holds the declarations and `execution` the statements,
    each as lines of Fortran; `arguments` are the names in the header.
    The line `! kernel` above the subroutine is the marker that discovery
    reports as `annotated`.
    """
    return dedent("""\
        ! kernel
        subroutine entry({arguments})
        {specification}
        {execution}
        end subroutine entry""").format(
        arguments=arguments, specification=specification, execution=execution
    )


def test_signature_order_and_case_insensitive_names(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                integer, intent(in) :: N
                real(knd), intent(out) :: A(:)
                integer :: I"""),
            dedent("""\
                do i = 1, n
                 a(I) = 3.0_knd
                end do"""),
            "A,N",
        ),
    )
    function = lower_file(path, "ENTRY")
    assert [symbol.name for symbol in function.parameters] == ["A", "N"]
    assert function.module == "example"
    assert [symbol.id for symbol in function.symbols] == list(
        range(len(function.symbols))
    )
    loop = function.body.statements[0]
    assert isinstance(loop, Loop)
    assignment = loop.body.statements[0]
    assert isinstance(assignment, Assignment)
    assert assignment.target.symbol is function.parameters[0]
    assert assignment.location.file_line.path == str(path)
    assert assignment.location.file_line.line == 12
    with pytest.raises(FrozenInstanceError):
        function.name = "changed"  # type: ignore[misc]


def test_repeated_inline_calls_have_distinct_locals_and_shared_actuals(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(out, inp, n)
            real(knd), intent(inout) :: out(:)
            real(knd), intent(in) :: inp(:)
            integer, intent(in) :: n
            integer :: i
            real(knd) :: t
            do i = 1, n
             t = inp(i) + 1.0_knd
             out(i) = t
            end do
            end subroutine helper
            ! kernel
            subroutine entry(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            integer :: i
            call helper(a,a,n)
            call HELPER(a,a,N)
            end subroutine entry"""),
    )
    function = lower_file(path, "entry")
    first, second = function.body.statements
    assert isinstance(first, Loop)
    assert isinstance(second, Loop)
    assert first.iterator != second.iterator
    assert len({symbol.id for symbol in function.symbols}) == len(
        function.symbols
    )
    first_t, first_out = first.body.statements
    second_t = second.body.statements[0]
    assert isinstance(first_t, Assignment)
    assert isinstance(second_t, Assignment)
    assert first_t.target.symbol != second_t.target.symbol
    assert isinstance(first_t.value, Binary)
    assert isinstance(first_t.value.left, ArrayAccess)
    assert (
        first_t.value.left.symbol is narrow(first_out, Assignment).target.symbol
    )
    (first_call,) = first_t.location.inlined_through_chain
    assert first_call.caller == "entry"
    assert first_call.callee == "helper"
    assert (
        first_t.location.inlined_through_chain
        != second_t.location.inlined_through_chain
    )


@pytest.mark.parametrize("offset", [0, -1, 1])
def test_inlined_array_aliases_participate_in_dependence_analysis(
    tmp_path: Path, offset: int
) -> None:
    subscript = "i" if offset == 0 else f"i{offset:+}"
    path = write_source_file(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine helper(out,inp,n)
            real(knd), intent(inout) :: out(:)
            real(knd), intent(in) :: inp(:)
            integer, intent(in) :: n
            integer :: i
            do i=2,n-1
             out(i)=inp({subscript})+1.0_knd
            enddo
            end subroutine helper
            ! kernel
            subroutine entry(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            call helper(a,a,n)
            end subroutine entry"""),
    )
    function = lower_file(path, "entry")
    if offset == 0:
        plan = build_execution_plan(function)
        assert len(plan.regions) == 1
        target, value = (
            plan.regions[0].assignments[0].target,
            plan.regions[0].assignments[0].value,
        )
        assert isinstance(value, Binary)
        assert isinstance(value.left, ArrayAccess)
        assert value.left.symbol is target.symbol
        return
    with pytest.raises(CompilationError, match="RAW|WAR") as failure:
        build_execution_plan(function)
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain
    assert "helper" in str(failure.value)
    assert "inlined through entry at" in str(failure.value)
    assert "witness" in str(failure.value)


def test_ordered_host_assignments_and_loops(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(inout) :: a(:)
                integer, intent(in) :: n
                integer :: i
                real(knd) :: t"""),
            dedent("""\
                do i=1,n
                 a(i)=1.0_knd
                enddo
                t=2.0_knd
                do i=1,n
                 a(i)=a(i)*t
                enddo
                t=3.0_knd"""),
        ),
    )
    function = lower_file(path, "entry")
    assert [type(node) for node in function.body.statements] == [
        Loop,
        Assignment,
        Loop,
        Assignment,
    ]


def test_size_dimensions_parentheses_and_literal_normalization(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(out), dimension(:,:) :: a
                integer, intent(in) :: n
                integer :: i,j"""),
            dedent("""\
                j = size(a,2)
                do i=1,size(a,1),+1
                 a(i,j)= (-(1.0d0 + 2.0_knd)) / (+3.0_knd)
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    assignment, loop = function.body.statements
    assert isinstance(assignment, Assignment)
    assert isinstance(assignment.value, Size)
    assert assignment.value.dimension == 2
    assert isinstance(loop, Loop)
    assert isinstance(loop.upper, Size)
    value = narrow(loop.body.statements[0], Assignment).value
    assert isinstance(value, Binary)
    assert value.operator == "/"
    assert isinstance(value.left, Unary)
    assert isinstance(value.left.operand, Binary)
    assert value.left.operand.left == Literal("1.0e0", ScalarType.REAL)


def test_unit_stride_and_comments_inside_loop(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(out) :: a(:)
                integer, intent(in) :: n
                integer :: i"""),
            dedent("""\
                ! before loop
                do i=1,n,1
                ! inside loop
                 a(i)=1.0_knd
                ! after assignment
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    assert isinstance(function.body.statements[0], Loop)
    assert len(function.body.statements[0].body.statements) == 1


def test_real_literal_precision_is_preserved(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            dedent("""\
                a(1)=0.1
                a(2)=0.1e0
                a(3)=0.1d0
                a(4)=0.1_knd
                a(5)=(0.1+0.2)*0.3_knd"""),
        ),
    )
    function = lower_file(path, "entry")
    literals = [
        narrow(narrow(statement, Assignment).value, Literal)
        for statement in function.body.statements[:4]
    ]
    assert [value.dtype for value in literals] == [
        ScalarType.REAL32,
        ScalarType.REAL32,
        ScalarType.REAL,
        ScalarType.REAL,
    ]
    expression = narrow(function.body.statements[4], Assignment).value
    assert isinstance(expression, Binary)
    assert isinstance(expression.left, Binary)
    assert narrow(expression.left.left, Literal).dtype == ScalarType.REAL32
    assert narrow(expression.left.right, Literal).dtype == ScalarType.REAL32
    assert narrow(expression.right, Literal).dtype == ScalarType.REAL


@pytest.mark.parametrize("expression", ["a(1) + 1_{}", "1_{} + a(1)"])
@pytest.mark.parametrize(
    ("kind", "declaration", "message"),
    [
        ("ik", "", "unresolved INTEGER kind parameter ik"),
        ("67", "", "unsupported INTEGER kind 67"),
        ("ik", "integer, parameter :: ik = 67", "unsupported INTEGER kind 67"),
        (
            "ik",
            "integer(4), parameter :: ik = 67",
            "unsupported INTEGER kind 67",
        ),
        (
            "ik",
            "integer, parameter :: ik = 8_67",
            "unsupported INTEGER kind 67",
        ),
        (
            "ik",
            "integer, parameter :: ik = selected_int_kind(39)",
            "unsupported INTEGER kind -1",
        ),
        (
            "ik",
            "use iso_c_binding, only: ik => c_long_double",
            "unsupported INTEGER kind 10",
        ),
        (
            "knd",
            "integer :: knd",
            "unresolved INTEGER kind parameter knd",
        ),
        (
            "ik",
            "use iso_fortran_env, only: ik => real128, ik => int16",
            "unresolved INTEGER kind parameter ik",
        ),
        (
            "ik",
            dedent("""\
                use iso_fortran_env, only: ik => real128
                use iso_c_binding, only: ik => c_bool"""),
            "unresolved INTEGER kind parameter ik",
        ),
    ],
)
def test_real_operand_requires_valid_integer_literal_kind(
    tmp_path: Path, expression: str, kind: str, declaration: str, message: str
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent(f"""\
                {declaration}
                real(8), intent(inout) :: a(:)"""),
            f"a(1) = {expression.format(kind)}",
            "a",
        ),
    )
    with pytest.raises(CompilationError, match=message):
        lower_file(path, "entry")


@pytest.mark.parametrize(
    "kind",
    [
        "1",
        "2",
        "4",
        "8",
        "16",
        "ik",
        "selected",
        "wide",
        "suffix",
        "explicit",
        "named",
        "int8",
        "int16",
        "real128",
        "c_bool",
        "c_char",
        "c_float128",
        "c_int",
        "c_int64_t",
        "byte",
    ],
)
@pytest.mark.parametrize(
    ("precision", "dtype"), [(4, ScalarType.REAL32), (8, ScalarType.REAL)]
)
def test_integer_literal_converts_to_kind_of_real_operand(
    tmp_path: Path, kind: str, precision: int, dtype: ScalarType
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent(f"""\
                use iso_fortran_env, only: int8, int16, real128
                use iso_c_binding, only: c_int, c_int64_t, byte => c_int8_t, &
                                        c_bool, c_char, c_float128
                real({precision}), intent(inout) :: a(:)
                integer, parameter :: ik = 8
                integer, parameter :: selected = selected_int_kind(15)
                integer, parameter :: wide = selected_int_kind(r=38)
                integer, parameter :: suffix = 8_4
                integer(4), parameter :: explicit = 8
                integer(kind=c_int), parameter :: named = 8"""),
            dedent(f"""\
                a(1) = a(1) + 1_{kind}
                a(2) = 1_{kind} + a(2)"""),
            "a",
        ),
    )
    *_, first, second = lower_file(path, "entry").body.statements
    assert narrow(narrow(first, Assignment).value, Binary).right == Literal(
        "1.0", dtype
    )
    assert narrow(narrow(second, Assignment).value, Binary).left == Literal(
        "1.0", dtype
    )


class Unsupported(NamedTuple):
    """The lines of an entry that lowering rejects, and its diagnostic."""

    # The declarations of the entry `entry(a,n)`.
    specification: str

    # The statements of the entry.
    execution: str

    # A part of the diagnostic, as a regular expression.
    message: str


UNSUPPORTED = [
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(inout) :: n",
        "",
        "writable scalar",
    ),
    Unsupported(
        "real(knd), pointer, intent(out) :: a(:)\ninteger, intent(in) :: n",
        "",
        "POINTER",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n
            real(knd) :: b(:)"""),
        "",
        "local arrays",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(0:)\ninteger, intent(in) :: n",
        "",
        "assumed shape",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n
            real(knd), save :: b"""),
        "",
        "SAVE",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n
            real(knd) :: b=1.0_knd"""),
        "",
        "initialized",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n
            integer :: i"""),
        dedent("""\
            do i=1,n,0
             a(i)=1.0_knd
            enddo"""),
        "stride must not be zero",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=erf(1.0_knd)",
        "unsupported intrinsic",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=2.0_knd**n",
        "INTEGER constant exponent",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=2_knd",
        "integer literal kinds",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n"""),
        "a(1)=2.0_knd**3_8",
        "integer literal kinds",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=a(1:2)",
        "scalar assignment requires a scalar expression",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=size(a,1.0)",
        "dimension must be INTEGER",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=size(a,2)",
        "outside rank",
    ),
    Unsupported(
        "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=missing",
        "undeclared",
    ),
    Unsupported(
        "real(knd), intent(in) :: a(:)\ninteger, intent(in) :: n",
        "a(1)=1.0_knd",
        "cannot write INTENT",
    ),
    Unsupported(
        dedent("""\
            real(knd), intent(out) :: a(:)
            integer, intent(in) :: n
            integer :: i"""),
        dedent("""\
            do i=1,n
             i=2
            enddo"""),
        "active loop iterator",
    ),
]


@pytest.mark.parametrize(("specification", "execution", "message"), UNSUPPORTED)
def test_unsupported_constructs_have_source_locations(
    tmp_path: Path, specification: str, execution: str, message: str
) -> None:
    path = write_source_file(
        tmp_path, write_one_routine(specification, execution)
    )
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.path == str(path)
    assert failure.value.location.file_line.line > 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ("a(:),n", "whole variables"),
        ("a,n+1", "whole variables"),
        ("a,b=n", "names argument b wrongly"),
        ("n,n", "type or rank mismatch"),
        ("a", "wrong number"),
    ],
)
def test_call_argument_contract(
    tmp_path: Path, arguments: str, message: str
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real(knd), intent(out) :: b(:)
            integer, intent(in) :: n
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            f"call helper({arguments})",
        ),
    )
    with pytest.raises(CompilationError, match=message):
        lower_file(path, "entry")


def test_readonly_dummy_argument_cannot_be_written_through_actual(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real(knd), intent(in) :: b(:)
            integer, intent(in) :: n
            b(1)=1.0_knd
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(inout) :: a(:)\ninteger, intent(in) :: n",
            "call helper(a,n)",
        ),
    )
    with pytest.raises(
        CompilationError, match="cannot write INTENT"
    ) as failure:
        lower_file(path, "entry")
    assert "helper" in str(failure.value)
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain


def test_readonly_actual_cannot_be_passed_to_writable_dummy_argument(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real(knd), intent(out) :: b(:)
            integer, intent(in) :: n
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(in) :: a(:)\ninteger, intent(in) :: n",
            "call helper(a,n)",
        ),
    )
    with pytest.raises(CompilationError, match="read-only variable"):
        lower_file(path, "entry")


def test_recursive_inline_cycle(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            "call helper(a,n)",
        )
        + dedent("""
            ! kernel
            subroutine helper(b,n)
            real(knd), intent(out) :: b(:)
            integer, intent(in) :: n
            call entry(b,n)
            end subroutine helper"""),
    )
    with pytest.raises(
        CompilationError, match="recursive kernel call"
    ) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain


def test_unused_unsupported_routine_does_not_change_entry(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine unused(a)
            logical, intent(out) :: a
            a=.true.
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            "a(1)=1.0_knd",
        ),
    )
    function = lower_file(path, "entry")
    assert len(function.body.statements) == 1


def test_unsupported_called_declaration_has_inlined_through_chain(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(a,n)
            real(knd), intent(out) :: a(:)
            integer, intent(inout) :: n
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            "call helper(a,n)",
        ),
    )
    with pytest.raises(CompilationError, match="writable scalar") as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain
    assert "entry at" in str(failure.value)


def test_helper_initializer_error_names_declaration_and_call(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            subroutine entry()
              call helper()
            end subroutine
            subroutine helper()
              real(8), parameter :: h = missing
            end subroutine"""),
    )

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert str(failure.value) == (
        f"{path}:10 (inlined through entry at {path}:7 -> helper): "
        "unknown or undeclared variable missing"
    )


def test_internal_helper_without_host_names_header_and_call(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            subroutine entry()
              call helper()
            contains
              subroutine helper()
              end subroutine
            end subroutine"""),
    )

    lowerer = _Lowerer(path)
    lowerer.discover(_parse_file(path))
    helper = lowerer.get_routine(("example", "entry::helper"))
    call_line = path.read_text().splitlines().index("  call helper()") + 1
    call = InlinedThroughCall("entry", FileLine(str(path), call_line), "helper")

    # Lower the helper directly because lowering entry keeps its host active.
    with pytest.raises(CompilationError) as failure:
        lowerer.lower_routine_body(
            helper,
            dummy_argument_bindings={},
            ancestors=("example::entry",),
            inlined_through_chain=(call,),
            active_iterators=frozenset(),
        )

    assert str(failure.value) == (
        f"{path}:9 (inlined through entry at {path}:{call_line} -> helper): "
        "internal helper requires its lexical host activation"
    )


def test_marked_entry_accepts_unannotated_helper(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            subroutine helper
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            "call helper",
        ),
    )
    assert lower_file(path, "entry").name == "entry"


def test_marker_comments_remain_discovery_metadata_without_file_header(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n", ""
        ),
        annotated=False,
    )
    assert lower_file(path, "entry").name == "entry"
    (candidate,) = discover_file(path)
    assert candidate.annotated


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_repository_stencils_lower_to_four_ordered_loop_regions(
    component: str,
) -> None:
    entry = f"CD{component.upper()}"
    function = lower_file(STENCILS[entry], entry)
    assert (
        sum(
            isinstance(statement, Loop)
            for statement in function.body.statements
        )
        == 4
    )
    for statement in function.body.statements:
        if isinstance(statement, Loop):
            assert statement.location.inlined_through_chain
        else:
            assert isinstance(narrow(statement, Assignment).target, Reference)


@pytest.mark.parametrize("rank", [1, 3, 4, 8])
@pytest.mark.parametrize(
    ("declaration", "dtype"),
    [
        ("integer", ScalarType.INTEGER),
        ("real(knd)", ScalarType.REAL),
        ("real", ScalarType.REAL32),
    ],
)
def test_assumed_shape_arrays_support_declared_ranks(
    tmp_path: Path, rank: int, declaration: str, dtype: ScalarType
) -> None:
    shape = ",".join(":" for _ in range(rank))
    indices = ",".join(
        "i" if dimension == 0 else "1" for dimension in range(rank)
    )
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent(f"""\
                {declaration}, intent(out) :: a({shape})
                integer, intent(in) :: n
                integer :: i"""),
            dedent(f"""\
                do i=1,n
                 a({indices})=i
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    array = function.parameters[0]
    assert array.rank == rank
    assert array.dtype == dtype
    loop = narrow(function.body.statements[0], Loop)
    target = narrow(loop.body.statements[0], Assignment).target
    assert isinstance(target, ArrayAccess)
    assert len(target.indices) == rank
    assert target.symbol is array


@pytest.mark.parametrize(
    ("written", "operator"),
    [
        (".eq.", "=="),
        (".NE.", "/="),
        (".lt.", "<"),
        (".le.", "<="),
        (".gt.", ">"),
        (".ge.", ">="),
        (">=", ">="),
    ],
)
def test_comparisons_have_one_spelling_in_ir(
    tmp_path: Path, written: str, operator: str
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            "real(knd), intent(out) :: a(:)\ninteger, intent(in) :: n",
            f"if (n {written} 2) a(1)=1.0_knd",
        ),
    )
    branch = lower_file(path, "entry").body.statements[0]
    assert isinstance(branch, If)
    assert isinstance(branch.condition, Binary)
    assert branch.condition.operator == operator


@pytest.mark.parametrize(
    "stride", ["2", "-2", "+3", "n", "n+1", "size(a,1)", "n-n"]
)
def test_integer_strides_are_preserved_as_typed_expressions(
    tmp_path: Path, stride: str
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(out) :: a(:)
                integer, intent(in) :: n
                integer :: i"""),
            dedent(f"""\
                do i=1,n,{stride}
                 a(i)=1.0_knd
                enddo"""),
        ),
    )
    loop = lower_file(path, "entry").body.statements[0]
    assert isinstance(loop, Loop)
    assert isinstance(loop.step, (Literal, Unary, Reference, Binary, Size))
    if stride == "-2":
        assert loop.step == Unary("-", Literal("2", ScalarType.INTEGER))
    elif stride == "n":
        assert isinstance(loop.step, Reference)
        assert loop.step.symbol.name == "n"


@pytest.mark.parametrize(
    ("stride", "message"),
    [
        ("0", "must not be zero"),
        ("-0", "must not be zero"),
        ("+0", "must not be zero"),
        ("2-2", "must not be zero"),
        ("-(3*2-6)", "must not be zero"),
        ("t", "INTEGER expressions"),
    ],
)
def test_invalid_loop_strides_have_source_locations(
    tmp_path: Path, stride: str, message: str
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(out) :: a(:)
                integer, intent(in) :: n
                integer :: i
                real(knd) :: t"""),
            dedent(f"""\
                do i=1,n,{stride}
                 a(i)=1.0_knd
                enddo"""),
        ),
    )
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.path == str(path)
    assert failure.value.location.file_line.line > 1


def test_target_attribute_does_not_change_storage_identity(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                integer, target, intent(in) :: n
                real(knd), target, contiguous, intent(inout) :: a(:)
                integer :: i"""),
            dedent("""\
                do i=1,n
                 a(i)=a(i)+1.0_knd
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    loop = narrow(function.body.statements[0], Loop)
    assignment = narrow(loop.body.statements[0], Assignment)
    assert assignment.target.symbol is function.parameters[0]
    value = narrow(assignment.value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is assignment.target.symbol


@pytest.mark.parametrize(
    ("declaration", "dtype"),
    [
        ("integer", ScalarType.INTEGER),
        ("real", ScalarType.REAL32),
        ("real(knd)", ScalarType.REAL),
    ],
)
def test_omitted_scalar_intent_is_readonly_value_input(
    tmp_path: Path, declaration: str, dtype: ScalarType
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent(f"""\
                real(knd), intent(out) :: a(:)
                {declaration} :: n
                integer :: i"""),
            dedent("""\
                do i=1,size(a,1)
                 a(i)=n
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    assert function.parameters[1].dtype == dtype
    assert function.parameters[1].intent == "in"
    path = write_source_file(
        tmp_path,
        write_one_routine(
            f"real(knd), intent(out) :: a(:)\n{declaration} :: n", "n=1"
        ),
    )
    with pytest.raises(CompilationError, match="cannot write INTENT"):
        lower_file(path, "entry")


def test_omitted_array_intent_conservatively_preserves_input_and_output(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                integer :: n
                real :: a(:)
                integer :: i"""),
            dedent("""\
                do i=1,n
                 a(i)=a(i)+0.5
                enddo"""),
        ),
    )
    function = lower_file(path, "entry")
    assert function.parameters[0].intent == "inout"
    assert function.parameters[0].dtype == ScalarType.REAL32
    assert function.parameters[1].intent == "in"


def test_default_real_local_and_dummy_types_survive_inlining(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real :: b(:), t
            integer :: n, i
            do i=1,n
             t=b(i)+0.1
             b(i)=t*2.0
            enddo
            end subroutine
            """)
        + write_one_routine("real :: a(:)\ninteger :: n", "call helper(a,n)"),
    )
    function = lower_file(path, "entry")
    loop = narrow(function.body.statements[0], Loop)
    assignment = narrow(loop.body.statements[0], Assignment)
    temporary = assignment.target.symbol
    assert temporary.dtype == ScalarType.REAL32
    assert not temporary.parameter
    value = narrow(assignment.value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is function.parameters[0]


@pytest.mark.parametrize("rank", [1, 2, 4, 8])
def test_size_without_dimension_lowers_to_total_extent_product(
    tmp_path: Path, rank: int
) -> None:
    shape = ",".join(":" for _ in range(rank))
    path = write_source_file(
        tmp_path,
        write_one_routine(
            f"integer :: a({shape}), n\ninteger :: count", "count=size(a)"
        ),
    )
    function = lower_file(path, "entry")
    value = narrow(function.body.statements[0], Assignment).value
    dimensions = []
    while isinstance(value, Binary):
        assert value.operator == "*"
        assert isinstance(value.right, Size)
        dimensions.append(value.right.dimension)
        assert value.right.symbol is function.parameters[0]
        value = value.left
    assert isinstance(value, Size)
    dimensions.append(value.dimension)
    assert dimensions[::-1] == list(range(1, rank + 1))


def test_size_without_dimension_requires_array(tmp_path: Path) -> None:
    path = write_source_file(
        tmp_path,
        write_one_routine(
            dedent("""\
                real(knd), intent(out) :: a(:)
                integer :: n
                integer :: count"""),
            "count=size(n)",
        ),
    )
    with pytest.raises(
        CompilationError, match="SIZE requires an array"
    ) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.line > 1


def test_readonly_actual_can_be_passed_to_readonly_helper_without_intent(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(dst,src,n)
            real(knd), intent(out) :: dst(:)
            real(knd) :: src(:)
            integer :: n,i
            do i=1,n
             dst(i)=src(i)+1.0_knd
            enddo
            end subroutine
            """)
        + write_one_routine(
            dedent("""\
                real(knd), intent(out) :: a(:)
                real(knd), intent(in) :: b(:)
                integer, intent(in) :: n"""),
            "call helper(a,b,n)",
            "a,b,n",
        ),
    )
    function = lower_file(path, "entry")
    loop = narrow(function.body.statements[0], Loop)
    value = narrow(narrow(loop.body.statements[0], Assignment).value, Binary)
    assert isinstance(value.left, ArrayAccess)
    assert value.left.symbol is function.parameters[1]
    assert value.left.symbol.intent == "in"


def test_helper_without_intent_cannot_write_through_readonly_actual(
    tmp_path: Path,
) -> None:
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(b,n)
            real(knd) :: b(:)
            integer :: n
            b(1)=1.0_knd
            end subroutine
            """)
        + write_one_routine(
            "real(knd), intent(in) :: a(:)\ninteger, intent(in) :: n",
            "call helper(a,n)",
        ),
    )
    with pytest.raises(
        CompilationError, match="cannot write INTENT"
    ) as failure:
        lower_file(path, "entry")
    assert "helper" in str(failure.value)
    assert failure.value.location is not None
    assert failure.value.location.inlined_through_chain


def test_assignment_to_function_reference_is_rejected(
    tmp_path: Path,
) -> None:
    statement = "f(a(1)) = 1.0_knd"
    path = write_source_file(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a)
                real(knd), intent(inout) :: a(:)
                {statement}
            end subroutine entry
            pure real(knd) function f(y)
                real(knd), value :: y
                f = y
            end function f
            """),
    )
    with pytest.raises(
        CompilationError, match="unknown or undeclared variable f"
    ) as failure:
        lower_file(path, "entry")

    lines = [line.strip() for line in path.read_text().splitlines()]
    assert failure.value.location is not None
    assert failure.value.location.file_line.line == lines.index(statement) + 1


def lower_reference_loop(tmp_path: Path, reference: str) -> Loop:
    """
    Lower an entry that assigns `reference`, a reference to a **Helper**, to
    each element of `a`, and return its loop.

    The Helpers are `twice(y)`, which returns `2 * y`, and `subtract(x, y)`,
    which returns `x - y`.
    """
    path = write_source_file(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a, n)
                real(knd), intent(inout) :: a(:)
                integer, intent(in) :: n
                integer :: i
                do i = 1, n
                    a(i) = {reference}
                end do
            end subroutine entry
            pure real(knd) function twice(y)
                real(knd), intent(in) :: y
                twice = 2 * y
            end function twice
            pure real(knd) function subtract(x, y)
                real(knd), intent(in) :: x, y
                subtract = x - y
            end function subtract
            """),
    )
    loop = lower_file(path, "entry").body.statements[0]
    assert isinstance(loop, Loop)
    return loop


@pytest.mark.parametrize(
    ("keyword", "positional"),
    [
        ("twice(y=a(i))", "twice(a(i))"),
        ("subtract(y=a(1), x=a(i))", "subtract(a(i), a(1))"),
        ("subtract(a(i), y=a(1))", "subtract(a(i), a(1))"),
        # fparser reads a reference with a REAL literal argument as a structure
        # constructor too, because no subscript can be one.
        ("subtract(a(i), 1.0_knd)", "subtract(a(i), (1.0_knd))"),
    ],
)
def test_reference_read_as_structure_constructor_lowers_as_positional(
    tmp_path: Path, keyword: str, positional: str
) -> None:
    assert lower_reference_loop(tmp_path, keyword) == lower_reference_loop(
        tmp_path, positional
    )


def test_structure_constructor_of_derived_type_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / "kernels.f90"
    path.write_text(
        dedent("""\
            module example
            implicit none
            type point
                real(8) :: x
            end type point
            contains
            subroutine entry(a)
                real(8), intent(inout) :: a(:)
                a(1) = point(x=a(1))
            end subroutine entry
            end module example
            """)
    )
    with pytest.raises(
        CompilationError,
        match=r"unsupported expression Structure_Constructor: point\(x = a\(1\)\)",
    ):
        lower_file(path, "entry")


@pytest.mark.parametrize(
    ("action", "message"),
    [("a(1)=missing", "unknown or undeclared"), ("n=0", "cannot write INTENT")],
)
def test_single_line_action_errors_retain_enclosing_source_line(
    tmp_path: Path, action: str, message: str
) -> None:
    statement = f"if(n>0) {action}"
    path = write_source_file(
        tmp_path,
        write_one_routine(
            "real(knd), intent(inout) :: a(:)\ninteger, intent(in) :: n",
            statement,
        ),
    )
    with pytest.raises(CompilationError, match=message) as failure:
        lower_file(path, "entry")
    assert failure.value.location is not None
    assert failure.value.location.file_line.path == str(path)
    assert (
        failure.value.location.file_line.line
        == path.read_text().splitlines().index(statement) + 1
    )
    assert failure.value.location.inlined_through_chain == ()


@pytest.mark.parametrize(
    "invalid", [False, True], ids=["lowered-action", "action-error"]
)
def test_inlined_single_line_actions_preserve_source_and_call_lines(
    tmp_path: Path, invalid: bool
) -> None:
    statement = "if(n>0) a(1)=" + ("missing" if invalid else "1")
    call = "if(n>0) call helper(a,n)"
    path = write_source_file(
        tmp_path,
        dedent("""\
            ! kernel
            subroutine helper(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            """)
        + statement
        + "\nend subroutine helper\n"
        + write_one_routine(
            "real(knd), intent(inout) :: a(:)\ninteger, intent(in) :: n", call
        ),
    )
    if invalid:
        with pytest.raises(
            CompilationError, match="unknown or undeclared"
        ) as failure:
            lower_file(path, "entry")
        location = failure.value.location
    else:
        function = lower_file(path, "entry")
        entry_if = narrow(function.body.statements[0], If)
        helper_if = narrow(entry_if.then_body.statements[0], If)
        location = helper_if.then_body.statements[0].location
    assert location is not None
    source = path.read_text().splitlines()
    assert location.file_line.path == str(path)
    assert location.file_line.line == source.index(statement) + 1
    assert location.inlined_through_chain == (
        InlinedThroughCall(
            "entry", FileLine(str(path), source.index(call) + 1), "helper"
        ),
    )


@pytest.mark.parametrize(
    "call", ["call sub(i, t)", "t = fun(i)"], ids=["subroutine", "function"]
)
def test_helper_called_in_loop_sees_its_counter(
    tmp_path: Path, call: str
) -> None:
    # The `k` loop indexes the private array `w`, so it is written out once per
    # iteration.
    # Its bounds are `i - 1` and `i + 1`, which is allowed only if `i` is the
    # counter of a loop around the call.
    path = write_source_file(
        tmp_path,
        dedent(f"""\
            ! kernel
            subroutine entry(a, n)
                integer, intent(in) :: n
                real(knd), intent(inout) :: a(:)
                real(knd) :: t
                integer :: i
                do i = 1, n
                    {call}
                    a(i) = t
                end do
            end subroutine entry
            pure subroutine sub(p, r)
                integer, intent(in) :: p
                real(knd), intent(out) :: r
                real(knd) :: w(3)
                integer :: k
                w = 1.0_knd
                r = 0.0_knd
                do k = p - 1, p + 1
                    r = r + w(k - p + 2)
                end do
            end subroutine sub
            pure function fun(p) result(r)
                integer, intent(in) :: p
                real(knd) :: r
                real(knd) :: w(3)
                integer :: k
                w = 1.0_knd
                r = 0.0_knd
                do k = p - 1, p + 1
                    r = r + w(k - p + 2)
                end do
            end function fun
            """),
    )
    (loop,) = lower_file(path, "entry").body.statements
    assert isinstance(loop, Loop)
    assert not any(isinstance(item, Loop) for item in loop.body.statements)
