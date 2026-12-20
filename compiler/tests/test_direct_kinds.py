"""INTEGER kind selectors in direct compilation and resident Entries."""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.driver.kernel_entry import compile_entry
from compiler.driver.options import CompilerOptions
from compiler.frontend.lowering import _Lowerer, _parse_file
from compiler.ir import CompilationError, SourceLocation
from compiler.offload.config import OffloadConfig
from compiler.tests.resident_application_support import prepare_sources


def write_shift(
    tmp_path: Path,
    specification: str,
    local: str = "",
    addition: str = "x(i) + 1_ik",
    precision: int = 8,
) -> Path:
    source = tmp_path / "shift.f90"
    source.write_text(
        dedent(f"""\
            module kinds
              integer, parameter :: base = 8, ik = base
            end module
            module k
              {specification}
            contains
              subroutine shift(n, x, y)
                {local}
                integer, intent(in) :: n
                real({precision}), contiguous, intent(in) :: x(:)
                real({precision}), contiguous, intent(inout) :: y(:)
                integer :: i
                do i = 1, n
                  y(i) = {addition}
                end do
              end subroutine
            end module
            """)
    )
    return source


def compile_shift(source: Path) -> str:
    compiled = compile_entry(
        source,
        "k::shift",
        options=CompilerOptions(),
        offload_config=OffloadConfig(),
    )
    return compiled.sources.artifacts["shared_entry.cu"]


def evaluate_ik(source: Path) -> int:
    lowerer = _Lowerer(source)
    lowerer.discover(_parse_file(source))
    routine = lowerer.get_routine(("k", "shift"))
    return routine.kinds.evaluate_constant(
        "ik", SourceLocation(routine.header_file_line, ())
    )


@pytest.mark.parametrize(
    "specification",
    [
        "use kinds, only: ik",
        "integer, parameter :: ik = selected_real_kind(15)",
        "integer(8), parameter :: ik = 8",
        "integer, parameter :: ik = 2**3",
        "integer ik; parameter(ik=8)",
    ],
)
@pytest.mark.parametrize(
    ("addition", "expected"),
    [("x(i) + 1_ik", "+ 1.0)"), ("1_ik + x(i)", "(1.0 +")],
)
def test_resolved_integer_kind_preserves_real_addition(
    tmp_path: Path, specification: str, addition: str, expected: str
) -> None:
    source = write_shift(tmp_path, specification, addition=addition)
    assert evaluate_ik(source) == 8
    assert expected in compile_shift(source)


def test_imported_initializer_uses_declaring_module(tmp_path: Path) -> None:
    source = write_shift(
        tmp_path, "use kinds, only: ik; integer, parameter :: base = 4"
    )
    assert evaluate_ik(source) == 8


def test_renamed_import_can_initialize_same_name_in_another_scope(
    tmp_path: Path,
) -> None:
    source = write_shift(
        tmp_path,
        "use kinds, only: other => ik; integer, parameter :: ik = other",
    )
    assert evaluate_ik(source) == 8


def test_local_named_constant_shadows_import(tmp_path: Path) -> None:
    source = write_shift(
        tmp_path, "use kinds, only: ik", "integer, parameter :: ik = 4"
    )
    assert evaluate_ik(source) == 4


@pytest.mark.parametrize(
    "specification",
    [
        "",
        "use kinds, only: base",
        "integer(8) :: ik = 8",
        "real ik; parameter(ik=8)",
        "integer(8), parameter :: ik(2) = 8",
    ],
)
def test_missing_scalar_integer_constant_stays_unresolved(
    tmp_path: Path, specification: str
) -> None:
    with pytest.raises(
        CompilationError, match="unresolved INTEGER kind parameter ik"
    ):
        evaluate_ik(write_shift(tmp_path, specification))


def test_unavailable_kind_still_has_value(tmp_path: Path) -> None:
    source = write_shift(tmp_path, "integer, parameter :: ik = 67")
    assert evaluate_ik(source) == 67


INVALID_KINDS = [
    ("ik", "", "unresolved INTEGER kind parameter ik"),
    ("67", "", "unsupported INTEGER kind 67"),
    ("ik", "integer, parameter :: ik = 67", "unsupported INTEGER kind 67"),
]


@pytest.mark.parametrize("expression", ["x(i) + 1_{}", "1_{} + x(i)"])
@pytest.mark.parametrize(
    ("selector", "specification", "diagnostic"), INVALID_KINDS
)
def test_real_addition_requires_valid_integer_literal_kind(
    tmp_path: Path,
    expression: str,
    selector: str,
    specification: str,
    diagnostic: str,
) -> None:
    addition = expression.format(selector)
    source = write_shift(tmp_path, specification, addition=addition)
    with pytest.raises(CompilationError, match=diagnostic) as error:
        compile_shift(source)
    assert error.value.location is not None
    line = error.value.location.file_line.line
    assert (
        source.read_text().splitlines()[line - 1].strip()
        == f"y(i) = {addition}"
    )


@pytest.mark.parametrize(
    ("selector", "specification", "diagnostic"), INVALID_KINDS
)
def test_invalid_integer_literal_kind_prevents_entry(
    tmp_path: Path, selector: str, specification: str, diagnostic: str
) -> None:
    source = write_shift(
        tmp_path, specification, addition=f"x(i) + 1_{selector}"
    )
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0
    (rejection,) = result["selection"]["rejected"]
    assert diagnostic in rejection["reason"]


@pytest.mark.parametrize(("precision", "converted"), [(4, "1.0f"), (8, "1.0")])
@pytest.mark.parametrize(
    ("selector", "local"),
    [
        ("1", ""),
        ("2", ""),
        ("4", ""),
        ("8", ""),
        ("16", ""),
        ("ik", "integer, parameter :: ik = 8"),
        ("ik", "integer(4), parameter :: ik = 8"),
        ("ik", "integer, parameter :: ik = 8_4"),
        ("ik", "integer, parameter :: ik = selected_real_kind(15)"),
        ("ik", "integer, parameter :: ik = selected_int_kind(15)"),
        ("ik", "integer, parameter :: ik = selected_int_kind(r=38)"),
        ("ik", "use iso_fortran_env, only: ik => int8"),
        ("ik", "use iso_c_binding, only: ik => c_int64_t"),
        ("ik", "use iso_c_binding, only: ik => c_int"),
    ],
)
def test_integer_literal_converts_to_kind_of_real_operand(
    tmp_path: Path, selector: str, local: str, precision: int, converted: str
) -> None:
    source = write_shift(
        tmp_path, "", local, f"1_{selector} + x(i) + 1_{selector}", precision
    )
    cuda = compile_shift(source)
    assert f"({converted} +" in cuda
    assert f"+ {converted})" in cuda


@pytest.mark.parametrize("expression", ["1_8", "x(i) ** 3_8"])
def test_integer_literal_kind_still_rejected_without_real_conversion(
    tmp_path: Path, expression: str
) -> None:
    source = write_shift(tmp_path, "", addition=expression)
    with pytest.raises(
        CompilationError, match="integer literal kinds are unsupported"
    ):
        compile_shift(source)


@pytest.mark.parametrize(
    ("specification", "diagnostic"),
    [
        ("integer, parameter :: ik = 8_67", "unsupported INTEGER kind 67"),
        ("integer, parameter :: ik = 8_ik", "cyclic kind parameter ik"),
        (
            "integer, parameter :: ik = selected_int_kind(39)",
            "unsupported INTEGER kind -1",
        ),
        (
            "use iso_c_binding, only: ik => c_long_double",
            "unsupported INTEGER kind 10",
        ),
        (
            "use iso_fortran_env, only: ik => int8, ik => int16",
            "unresolved INTEGER kind parameter ik",
        ),
        (
            "integer, dimension(1), parameter :: ik = 8",
            "unresolved INTEGER kind parameter ik",
        ),
    ],
)
def test_invalid_named_selector_prevents_integer_literal_conversion(
    tmp_path: Path, specification: str, diagnostic: str
) -> None:
    with pytest.raises(CompilationError, match=diagnostic):
        compile_shift(write_shift(tmp_path, specification))
