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
    function_suffix: str
    result_name: str


# `label` is a constant each source declares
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
def test_header_gives_result_name(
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
def test_lowering_rejects_helper_with_bind(
    tmp_path: Path, header: FunctionHeader
) -> None:
    path = write_called_function(tmp_path, header)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert failure.value.message == "BIND function suffixes are unsupported"

    # Line 16: header of `f`.
    assert failure.value.location.line == 16

    assert failure.value.location.call_stack == (
        f"entry at {path}:6 -> middle",
        f"middle at {path}:10 -> f",
    )


@each_bind
def test_discovery_reports_only_callers_of_helper_with_bind(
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


def analyze_loop_setting_result(
    tmp_path: Path, header: FunctionHeader
) -> SourceEffects:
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
def test_header_declares_result(tmp_path: Path, header: FunctionHeader) -> None:
    analysis = analyze_loop_setting_result(tmp_path, header)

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
def test_loop_setting_result_cannot_become_entry(
    tmp_path: Path, header: FunctionHeader
) -> None:
    # `extract_region` makes an entry from a selected routine's loops, here `f`.
    # The entry does not pass back scalars, such as `f`'s result.
    # So the loop must be rejected, or `f`'s caller would get a wrong value.
    analysis = analyze_loop_setting_result(tmp_path, header)
    function = analysis.numerical_helpers["example::f"]
    loop = require_part(function.execution, "Block_Nonlabel_Do_Construct")

    with pytest.raises(
        CompilationError, match="loop-written scalar is live after the region"
    ):
        extract_region(analysis, function, (loop,))


@each_header
def test_embedded_helper_assigns_to_own_result(
    tmp_path: Path, header: FunctionHeader
) -> None:
    path = tmp_path / "example.f90"

    # `extract_region` makes an entry from the loop in selected routine `fill`.
    # The entry gets `fort_helper_0`, an embedded helper copied from `f`.
    # Without a RESULT clause, `f = i` must become `fort_helper_0 = i`.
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

    result_name = (
        "fort_helper_0" if header.result_name == "f" else header.result_name
    )
    copy = source[source.index("FUNCTION fort_helper_0") :]
    assert f"\n{result_name} = i\n" in copy


@each_header
def test_result_leaves_function_by_own_name(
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


def write_sum_into_result(header: FunctionHeader) -> str:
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
def test_sum_into_result_is_rewritten_as_without_bind(
    header: FunctionHeader,
) -> None:
    expected, (expected_record,) = lower_reductions(
        write_sum_into_result(FunctionHeader("", "f")), ["example::f"]
    )

    # Loop was rewritten: otherwise the record would hold a reason.
    assert expected_record["variables"] == ["f"]

    text, (record,) = lower_reductions(
        write_sum_into_result(header), ["example::f"]
    )
    assert record == expected_record
    assert text == expected.replace(
        "real(8) function f() \n",
        f"real(8) function f() {header.function_suffix}\n",
    )


@each_header
def test_pruned_copy_assigns_to_own_result(
    header: FunctionHeader,
) -> None:
    # Selected routine `fill` calls `f` without its optional `factor`.
    # For that call, `prepare_helpers` writes `f_fort_1`, a pruned copy of `f`
    # without `factor`.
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

    result_name = (
        "f_fort_1" if header.result_name == "f" else header.result_name
    )

    # `present(factor)` line is gone, since `factor` is never passed.
    pruned_copy = dedent(f"""\
        pure real(8) function f_fort_1(x) {header.function_suffix}
            real(8), intent(in) :: x
            {result_name} = x
        end function
        """)
    assert pruned_copy in text
