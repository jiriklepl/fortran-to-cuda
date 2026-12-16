"""
The result of a function has the name in the RESULT clause of its header, and
without that clause the name of the function.
`bind(c)` in the header does not change that.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Function_Stmt, Function_Subprogram
from fparser.two.utils import walk

from compiler.frontend import discover_file, lower_file
from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import (
    get_result_name,
    parse_fortran,
    require_part,
)
from compiler.ir import CompilationError
from compiler.resident.helpers import prepare_helpers
from compiler.resident.procedures import collect_escaping_names
from compiler.resident.reductions import lower_reductions
from compiler.scopes.regions import extract_region


class FunctionHeader(NamedTuple):
    """A header of the function `f`, and the name it gives to the result."""

    # What follows the dummy arguments, such as `result(r) bind(c)`.
    function_suffix: str

    # The name of the variable that holds the value the function returns.
    # It is `r` with `result(r)`, and `f` without a RESULT clause
    # (for fucntion named `f`).
    result_name: str


# The headers with `bind(c)` and no RESULT clause.
BIND_ALONE = (
    FunctionHeader("bind(c)", "f"),
    FunctionHeader("bind(c, name='x')", "f"),
    FunctionHeader("bind(c, name=label)", "f"),
)

HEADERS = (
    FunctionHeader("", "f"),
    FunctionHeader("result(r)", "r"),
    FunctionHeader("result(r) bind(c)", "r"),
    FunctionHeader("bind(c) result(r)", "r"),
    *BIND_ALONE,
)

each_header = pytest.mark.parametrize(
    "header", HEADERS, ids=lambda header: header.function_suffix or "no suffix"
)

each_bind = pytest.mark.parametrize(
    "header",
    [header for header in HEADERS if "bind" in header.function_suffix],
    ids=lambda header: header.function_suffix,
)

each_bind_alone = pytest.mark.parametrize(
    "header", BIND_ALONE, ids=lambda header: header.function_suffix
)


@each_header
def test_the_header_gives_the_name_of_the_result(
    header: FunctionHeader,
) -> None:
    tree = parse_fortran(
        dedent(f"""\
            REAL(8) FUNCTION F(I) {header.function_suffix.upper()}
            END FUNCTION
            """)
    )
    (statement,) = walk(tree, Function_Stmt)
    assert get_result_name(statement) == header.result_name


def write_called_function(tmp_path: Path, header: FunctionHeader) -> Path:
    """
    Write a file where the subroutine `entry` calls the function `f` through
    the subroutine `middle`, and the subroutine `alone` does not call it.
    """
    path = tmp_path / "example.f90"
    path.write_text(
        dedent(f"""\
            module example
            character(*), parameter :: label = 'x'
            contains
            subroutine entry(a)
                real(8), intent(out) :: a(:)
                call middle(a)
            end subroutine
            subroutine middle(a)
                real(8), intent(out) :: a(:)
                a(1) = f(1)
            end subroutine
            subroutine alone(a)
                real(8), intent(out) :: a(:)
                a(1) = 1
            end subroutine
            pure real(8) function f(i) {header.function_suffix}
                integer, intent(in) :: i
                {header.result_name} = i
            end function
            end module
            """)
    )
    return path


@each_bind
def test_lowering_rejects_a_helper_with_bind(
    tmp_path: Path, header: FunctionHeader
) -> None:
    path = write_called_function(tmp_path, header)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")
    assert failure.value.message == "BIND function suffixes are unsupported"

    # The line of the header of `f`, and the inlined-through chain.
    assert failure.value.location.line == 16
    assert failure.value.location.call_stack == (
        f"entry at {path}:6 -> middle",
        f"middle at {path}:10 -> f",
    )


@each_bind
def test_discovery_reports_only_the_callers_of_a_helper_with_bind(
    tmp_path: Path, header: FunctionHeader
) -> None:
    candidates = {
        candidate.name: candidate
        for candidate in discover_file(write_called_function(tmp_path, header))
    }
    assert not candidates["entry"].lowerable
    assert "BIND function suffixes are unsupported" in (
        candidates["entry"].reason or ""
    )
    assert candidates["alone"].lowerable


def analyze_function(tmp_path: Path, header: FunctionHeader) -> SourceEffects:
    """
    Analyze a module `example` whose function `f` sets its result in a loop.

    Its header has the suffix of `header`, and its type is `real(8)`.
    """
    path = tmp_path / "example.f90"
    path.write_text(
        dedent(f"""\
            module example
            character(*), parameter :: label = 'x'
            contains
            real(8) function f(a) {header.function_suffix}
                real(8), intent(inout) :: a(:)
                integer :: k
                do k = 1, size(a)
                    {header.result_name} = a(k)
                    a(k) = 2
                end do
            end function
            end module
            """)
    )
    return SourceEffects([path])


@each_header
def test_the_header_declares_the_result(
    tmp_path: Path, header: FunctionHeader
) -> None:
    analysis = analyze_function(tmp_path, header)
    bindings = analysis.numerical_helpers["example::f"].scope.bindings
    assert bindings.keys() == {"a", "k", header.result_name}

    result = bindings[header.result_name]
    assert (result.root, result.dtype, result.kind, result.rank) == (
        f"example::f::{header.result_name}",
        "real",
        8,
        0,
    )


@each_header
def test_a_region_that_sets_the_result_is_rejected(
    tmp_path: Path, header: FunctionHeader
) -> None:
    analysis = analyze_function(tmp_path, header)
    function = analysis.numerical_helpers["example::f"]
    loop = require_part(function.execution, "Block_Nonlabel_Do_Construct")

    # The caller of the function reads the result after the region.
    with pytest.raises(
        CompilationError, match="loop-written scalar is live after the region"
    ):
        extract_region(analysis, function, (loop,))


@each_header
def test_the_copy_of_a_helper_assigns_to_its_own_result(
    tmp_path: Path, header: FunctionHeader
) -> None:
    path = tmp_path / "example.f90"
    path.write_text(
        dedent(f"""\
            module example
            character(*), parameter :: label = 'x'
            contains
            subroutine fill(a)
                real(8), intent(inout) :: a(:)
                integer :: k
                do k = 1, size(a)
                    a(k) = f(k)
                end do
            end subroutine
            pure real(8) function f(i) {header.function_suffix}
                integer, intent(in) :: i
                {header.result_name} = i
            end function
            end module
            """)
    )
    analysis = SourceEffects([path])
    routine = analysis.routines["example::fill"]
    loop = require_part(routine.execution, "Block_Nonlabel_Do_Construct")
    source = extract_region(analysis, routine, (loop,)).source

    # A result with a name of its own keeps it.
    result_name = (
        "fort_helper_0" if header.result_name == "f" else header.result_name
    )
    copy = source[source.index("FUNCTION fort_helper_0") :]
    assert f"\n{result_name} = i\n" in copy


@each_header
def test_the_result_leaves_the_function_by_its_own_name(
    header: FunctionHeader,
) -> None:
    tree = parse_fortran(
        dedent(f"""\
            real(8) function f(i) {header.function_suffix}
                integer, intent(in) :: i
                {header.result_name} = i
            end function
            """)
    )
    (function,) = walk(tree, Function_Subprogram)
    assert collect_escaping_names(function) == {"i", header.result_name}


def write_sum(header: FunctionHeader) -> str:
    """
    Write a module `example` whose function `f` sums an array in a loop.

    The directive above the loop allows any order of the sum.
    """
    return dedent(f"""\
        module example
            character(*), parameter :: label = 'x'
            real(8), allocatable :: mass(:)
        contains
            real(8) function f() {header.function_suffix}
                integer :: q
                {header.result_name} = 0
                !$fort reduction(+: {header.result_name})
                do q = 1, size(mass)
                    {header.result_name} = {header.result_name} + mass(q)
                end do
            end function
        end module
        """)


@each_bind_alone
def test_a_sum_into_the_result_is_rewritten_as_without_bind(
    header: FunctionHeader,
) -> None:
    expected, (expected_record,) = lower_reductions(
        write_sum(FunctionHeader("", "f")), ["example::f"]
    )
    assert expected_record["variables"] == ["f"]

    text, (record,) = lower_reductions(write_sum(header), ["example::f"])
    assert record == expected_record
    assert text == expected.replace(
        "real(8) function f() \n",
        f"real(8) function f() {header.function_suffix}\n",
    )


@each_header
def test_the_version_of_a_helper_assigns_to_its_own_result(
    header: FunctionHeader,
) -> None:
    source = dedent(f"""\
        module example
        character(*), parameter :: label = 'x'
        contains
        subroutine fill(a)
        real(8), intent(inout) :: a(:)
        integer :: k
        do k = 1, size(a)
        a(k) = f(a(k))
        end do
        end subroutine
        pure real(8) function f(x, factor) {header.function_suffix}
        real(8), intent(in) :: x
        real(8), intent(in), optional :: factor
        {header.result_name} = x
        if (present(factor)) {header.result_name} = factor * x
        end function
        end module
        """)
    text, (record,) = prepare_helpers(source, ["example::fill"])
    assert record["version"] == "f_fort_1"

    # A result with a name of its own keeps it.
    result_name = (
        "f_fort_1" if header.result_name == "f" else header.result_name
    )
    version = dedent(f"""\
        pure real(8) function f_fort_1(x) {header.function_suffix}
        real(8), intent(in) :: x
        {result_name} = x
        end function
        """)
    assert version in text
