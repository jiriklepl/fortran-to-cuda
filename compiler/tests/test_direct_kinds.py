"""INTEGER kind selectors in direct compilation."""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.driver.kernel_entry import compile_entry
from compiler.driver.options import CompilerOptions
from compiler.frontend.lowering import _Lowerer, _parse_file
from compiler.ir import CompilationError, SourceLocation
from compiler.offload.config import OffloadConfig


def write_shift(
    tmp_path: Path,
    specification: str,
    local: str = "",
    addition: str = "x(i) + 1_ik",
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
                integer, intent(in) :: n
                real(8), contiguous, intent(in) :: x(:)
                real(8), contiguous, intent(inout) :: y(:)
                integer :: i
                {local}
                do i = 1, n
                  y(i) = {addition}
                end do
              end subroutine
            end module
            """)
    )
    return source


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

    compiled = compile_entry(
        source,
        "k::shift",
        options=CompilerOptions(),
        offload_config=OffloadConfig(),
    )
    assert expected in compiled.sources.artifacts["shared_entry.cu"]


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
