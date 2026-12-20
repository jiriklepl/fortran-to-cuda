"""INTEGER kind selectors in direct compilation and resident Entries."""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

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
    precision: int | str = 8,
    module: str = "kinds",
    exports: str = "integer, parameter :: base = 8, ik = base",
) -> Path:
    source = tmp_path / "shift.f90"
    source.write_text(
        dedent(f"""\
            module {module}
              {exports}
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
        "integer, parameter :: ik = selected_real_kind(15,307)",
        "integer, parameter :: ik = selected_real_kind(r=300)",
        "integer, parameter :: ik = selected_real_kind(r=307,p=15)",
        "integer(8), parameter :: ik = 8",
        "integer, parameter :: k8 = 8; integer(k8), parameter :: ik = 8",
        "integer(missing) :: unused; integer, parameter :: ik = 8",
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
def test_missing_scalar_integer_named_constant_stays_unresolved(
    tmp_path: Path, specification: str
) -> None:
    with pytest.raises(
        CompilationError, match="unresolved INTEGER kind parameter ik"
    ):
        evaluate_ik(write_shift(tmp_path, specification))


def test_unavailable_kind_still_has_value(tmp_path: Path) -> None:
    source = write_shift(tmp_path, "integer, parameter :: ik = 67")
    assert evaluate_ik(source) == 67


class InvalidKind(NamedTuple):
    selector: str
    specification: str
    diagnostic: str


INVALID_KINDS = [
    InvalidKind("ik", "", "unresolved INTEGER kind parameter ik"),
    InvalidKind("67", "", "unsupported INTEGER kind 67"),
    InvalidKind(
        "ik", "integer, parameter :: ik = 67", "unsupported INTEGER kind 67"
    ),
]


@pytest.mark.parametrize("expression", ["x(i) + 1_{}", "1_{} + x(i)"])
@pytest.mark.parametrize("case", INVALID_KINDS)
def test_real_addition_requires_valid_integer_literal_kind(
    tmp_path: Path,
    expression: str,
    case: InvalidKind,
) -> None:
    addition = expression.format(case.selector)
    source = write_shift(tmp_path, case.specification, addition=addition)
    with pytest.raises(CompilationError, match=case.diagnostic) as error:
        compile_shift(source)
    assert error.value.location is not None
    line = error.value.location.file_line.line
    assert (
        source.read_text().splitlines()[line - 1].strip()
        == f"y(i) = {addition}"
    )


@pytest.mark.parametrize("case", INVALID_KINDS)
def test_invalid_integer_literal_kind_prevents_entry(
    tmp_path: Path, case: InvalidKind
) -> None:
    source = write_shift(
        tmp_path, case.specification, addition=f"x(i) + 1_{case.selector}"
    )
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0
    (rejection,) = result["selection"]["rejected"]
    assert case.diagnostic in rejection["reason"]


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
        ("ik", "use iso_fortran_env, only: ik => character_storage_size"),
        ("ik", "use iso_fortran_env, only: ik => file_storage_size"),
        ("ik", "use iso_fortran_env, only: ik => current_team"),
        ("ik", "use iso_fortran_env, only: ik => parent_team"),
        ("ik", "use iso_fortran_env, only: ik => stat_locked"),
        ("ik", "use iso_fortran_env, only: ik => stat_locked_other_image"),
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
        ("integer(67), parameter :: ik = 8", "unsupported INTEGER kind 67"),
        (
            "use iso_fortran_env, only: ik => numeric_storage_size",
            "unsupported INTEGER kind 32",
        ),
        (
            "integer(missing), parameter :: ik = 8",
            "unresolved INTEGER kind parameter missing",
        ),
        (
            "integer ik; dimension ik(1); parameter(ik=8)",
            "unresolved INTEGER kind parameter ik",
        ),
        (
            "dimension ik(1); integer, parameter :: ik = 8",
            "unresolved INTEGER kind parameter ik",
        ),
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


@pytest.mark.parametrize(
    "exports",
    [
        "use iso_fortran_env, only: ik => int64",
        "use iso_c_binding, only: ik => c_int",
    ],
)
def test_integer_literal_kind_follows_intrinsic_reexport(
    tmp_path: Path, exports: str
) -> None:
    source = write_shift(tmp_path, "use kinds, only: ik", exports=exports)
    assert "+ 1.0)" in compile_shift(source)


def test_source_module_takes_precedence_over_intrinsic(tmp_path: Path) -> None:
    source = write_shift(
        tmp_path,
        "use iso_c_binding, only: ik => c_int",
        module="iso_c_binding",
        exports="integer, parameter :: c_int = 67",
    )
    assert evaluate_ik(source) == 67
    with pytest.raises(CompilationError, match="unsupported INTEGER kind 67"):
        compile_shift(source)

    source = write_shift(
        tmp_path,
        "use, intrinsic :: iso_c_binding, only: ik => c_int",
        module="iso_c_binding",
        exports="integer, parameter :: c_int = 67",
    )
    assert "+ 1.0)" in compile_shift(source)


@pytest.mark.parametrize(
    ("specification", "selector"),
    [
        ("use kinds, only: ik; use iso_fortran_env, only: ik => int32", "ik"),
        ("use kinds, only: ik, ik => base", "ik"),
        ("use kinds, only: ik; use outside, only: ik", "ik"),
        (
            "use iso_fortran_env; use iso_fortran_env, only: ik => int64",
            "int64",
        ),
    ],
)
def test_literal_rejects_ambiguous_or_hidden_import(
    tmp_path: Path, specification: str, selector: str
) -> None:
    source = write_shift(
        tmp_path,
        specification,
        addition=f"x(i) + 1_{selector}",
        exports="integer, parameter :: ik = 67, base = 8",
    )
    with pytest.raises(
        CompilationError, match=f"unresolved INTEGER kind parameter {selector}"
    ):
        compile_shift(source)


@pytest.mark.parametrize(
    ("local", "name"),
    [
        ("use iso_fortran_env, only: ik => output_unit", "ik"),
        ("use iso_c_binding", "c_null_char"),
        ("use iso_c_binding", "c_null_ptr"),
        ("use ieee_arithmetic", "ieee_positive_inf"),
        ("use ieee_arithmetic", "ieee_overflow"),
        ("use ieee_exceptions", "ieee_overflow"),
    ],
)
def test_unknown_local_import_hides_host_kind(
    tmp_path: Path, local: str, name: str
) -> None:
    source = write_shift(
        tmp_path,
        f"integer, parameter :: {name} = 8",
        local,
        f"x(i) + 1_{name}",
    )
    with pytest.raises(
        CompilationError, match=f"unresolved INTEGER kind parameter {name}"
    ):
        compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
def test_local_logical_kind_shadows_host_kind(
    tmp_path: Path, bits: int
) -> None:
    source = write_shift(
        tmp_path,
        "integer, parameter :: ik = 67",
        f"use iso_fortran_env, only: ik => logical{bits}",
    )
    assert "+ 1.0)" in compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 1


@pytest.mark.parametrize("precision", [19, 20, 33])
def test_wide_real_kind_selects_available_integer_kind(
    tmp_path: Path, precision: int
) -> None:
    source = write_shift(
        tmp_path, f"integer, parameter :: ik = selected_real_kind({precision})"
    )
    assert evaluate_ik(source) == 16
    assert "+ 1.0)" in compile_shift(source)


@pytest.mark.parametrize("arguments", ["16", "18", "15,308"])
def test_extended_real_kind_selects_unavailable_integer_kind(
    tmp_path: Path, arguments: str
) -> None:
    source = write_shift(
        tmp_path, f"integer, parameter :: ik = selected_real_kind({arguments})"
    )
    assert evaluate_ik(source) == 10
    with pytest.raises(CompilationError, match="unsupported INTEGER kind 10"):
        compile_shift(source)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("iso_c_binding", "c_wp"),
        ("ieee_arithmetic", "ieee_wp"),
        ("ieee_exceptions", "ieee_positive_inf"),
        ("ieee_exceptions", "ieee_class"),
        ("ieee_arithmetic", "ieee_datatype"),
        ("ieee_arithmetic", "ieee_next_up"),
        ("iso_fortran_env", "notify_type"),
    ],
)
@pytest.mark.parametrize("literal", ["1", "1.0"])
def test_unexported_intrinsic_name_preserves_host_kind(
    tmp_path: Path, module: str, name: str, literal: str
) -> None:
    source = write_shift(
        tmp_path,
        f"integer, parameter :: {name} = 8",
        f"use {module}",
        f"x(i) + {literal}_{name}",
    )
    assert "+ 1.0)" in compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 1


def test_intrinsic_prefix_preserves_real_type_spec(tmp_path: Path) -> None:
    source = write_shift(
        tmp_path,
        "integer, parameter :: c_wp = 8",
        "use iso_c_binding",
        "x(i) + 1",
        precision="c_wp",
    )
    assert "+ 1)" in compile_shift(source)


def test_wildcard_export_shadows_host_kind(tmp_path: Path) -> None:
    source = write_shift(
        tmp_path,
        "integer, parameter :: c_long_double = 8",
        "use iso_c_binding",
        "x(i) + 1_c_long_double",
    )
    with pytest.raises(CompilationError, match="unsupported INTEGER kind 10"):
        compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0


@pytest.mark.parametrize(
    ("host", "local", "entries"),
    [(67, "logical64", 1), (8, "numeric_storage_size", 0)],
)
def test_initializer_uses_local_intrinsic_import(
    tmp_path: Path, host: int, local: str, entries: int
) -> None:
    source = write_shift(
        tmp_path,
        f"integer, parameter :: base = {host}",
        f"use iso_fortran_env, only: base => {local}; integer, parameter :: ik = base",
    )
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == entries


@pytest.mark.parametrize(
    "specification",
    [
        "use omp_lib; use iso_fortran_env, only: ik => real64",
        "use iso_fortran_env, only: ik => real64; use omp_lib",
        "use omp_lib; use kinds, only: ik",
    ],
)
@pytest.mark.parametrize("literal", ["1_ik", "1.0_ik"])
def test_whole_use_preserves_explicit_kind(
    tmp_path: Path, specification: str, literal: str
) -> None:
    source = write_shift(tmp_path, specification, addition=f"x(i) + {literal}")
    assert evaluate_ik(source) == 8
    assert "+ 1.0)" in compile_shift(source)


@pytest.mark.parametrize(
    "exports",
    ["integer, parameter :: ik = 8", "use iso_fortran_env, only: ik => int64"],
)
def test_two_use_lists_can_name_same_origin(
    tmp_path: Path, exports: str
) -> None:
    source = write_shift(
        tmp_path,
        "use origin, only: ik; use kinds, only: ik",
        exports="use origin, only: ik",
    )
    source.write_text(
        dedent(f"""\
            module origin
              {exports}
            end module
            """)
        + source.read_text()
    )
    assert evaluate_ik(source) == 8
    assert "+ 1.0)" in compile_shift(source)


def test_kind_rejects_unavailable_integer_before_addition(
    tmp_path: Path,
) -> None:
    source = write_shift(tmp_path, "integer, parameter :: ik = kind(1_3) + 1")
    with pytest.raises(CompilationError, match="unsupported INTEGER kind 3"):
        compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0


def test_kind_of_available_integer_can_select_literal(tmp_path: Path) -> None:
    source = write_shift(tmp_path, "integer, parameter :: ik = kind(1_2) * 4")
    assert "+ 1.0)" in compile_shift(source)
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 1


def test_imported_initializer_checks_kind_before_substitution(
    tmp_path: Path,
) -> None:
    source = write_shift(
        tmp_path,
        "use kinds, only: ik",
        exports="integer, parameter :: ik = kind(1_3) + 1",
    )
    result, _ = prepare_sources(tmp_path, (source,), ("k::*",))
    assert result["selection"]["entries"] == 0
