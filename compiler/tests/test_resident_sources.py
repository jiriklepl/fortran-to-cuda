"""Whole-source preparation for a resident build: anchors, preprocessing and entry guards."""
import shutil
from pathlib import Path

import pytest

from compiler.resident.anchors import (
    find_all_calls,
    find_call_span,
    find_once,
    find_routine_span,
    find_unique_span,
    parse_fortran,
    replace_once,
)
from compiler.resident.configure import configure_sources
from compiler.resident.procedures import Selected
from compiler.scopes.resident_entries import (
    compile_resident_entry,
    export_resident_entries,
    pass_scalars_by_value,
)

STEP = """module stepping
  implicit none
contains
  subroutine run_step(a, b, c)
    integer :: a, b, c
    call compute_flux( &
      a, &
      b, c)   ! fluxes first
    if (a > 0) then
      call finish(a)
    end if
  end subroutine run_step
  subroutine finish(a)
    integer :: a
    a = 0
  end subroutine finish
end module stepping
"""


def test_an_anchor_survives_reformatting_and_comments_but_must_be_unique():
    exact = "    if (a > 0) then\n"
    assert STEP[slice(*find_unique_span(STEP, exact))] == exact
    # Different spacing, case and a trailing comment still name the same statement.
    start, end = find_unique_span(STEP, "IF ( a>0 ) THEN   ! positive only\n")
    assert STEP[start:end].strip() == "if (a > 0) then"
    assert find_once(STEP, "call finish(a)") == STEP.index("call finish(a)")
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "integer :: a")
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "call missing()")
    with pytest.raises(ValueError, match="no flux call"):
        find_unique_span(STEP, "call missing()", message="no flux call")


def test_text_is_replaced_or_inserted_relative_to_an_anchor():
    anchor = "      call finish(a)\n"
    assert "      call finish(b)\n" in replace_once(STEP, anchor, "      call finish(b)\n")
    before = replace_once(STEP, anchor, "      a = a + 1\n", insert=True)
    assert "      a = a + 1\n      call finish(a)\n" in before
    after = replace_once(STEP, anchor, "      a = a + 1\n", insert=True, after=True)
    assert "      call finish(a)\n      a = a + 1\n" in after


def test_procedures_and_calls_are_located_through_the_parse():
    start, end = find_routine_span(STEP, "run_step")
    assert STEP[start:end].lstrip().startswith("subroutine run_step(a, b, c)")
    assert STEP[start:end].endswith("end subroutine run_step")
    first, last, text, arguments = find_call_span(STEP, "compute_flux", within_routine="run_step")
    assert STEP[first:last] == text
    assert arguments == ["a", "b", "c"]
    assert len(find_all_calls(STEP, "finish")) == 1
    with pytest.raises(ValueError, match="one complete original"):
        find_routine_span(STEP, "absent")


def test_blocks_of_an_undefined_macro_are_dropped_before_parsing():
    source = """module exchange
contains
  subroutine halo(a)
    real :: a(:)
#ifdef DISTRIBUTED
    call exchange_with_neighbours(a
#else
    a(1) = a(size(a))
#endif
  end subroutine halo
end module exchange
"""
    tree = parse_fortran(source, undefined=("DISTRIBUTED",))
    assert "a(1) = a(SIZE(a))" in str(tree)
    assert "exchange_with_neighbours" not in str(tree)
    start, end = find_routine_span(source, "halo", undefined=("DISTRIBUTED",))
    assert source[start:end].lstrip().startswith("subroutine halo(a)")


def test_a_text_holds_a_selected_procedure_only_where_it_declares_one_of_its_name():
    text = "module walls\ncontains\nsubroutine stress(a)\nend subroutine\nend module\nprogram driver\nend program\n"
    assert Selected.of(["walls::stress"]).may_hold(text)
    assert Selected.of(["walls::*"]).may_hold(text)
    assert Selected.of(["*::stress"]).may_hold(text)
    assert Selected.of(["$program::driver"]).may_hold(text)
    # A pattern for whichever module does not hold in a text without the procedure, nor one for another module.
    assert not Selected.of(["*::viscosity"]).may_hold(text)
    assert not Selected.of(["flow::stress", "walls::viscosity"]).may_hold(text)
    # The procedures themselves, by their qualified names in whatever case the patterns were written.
    selected = Selected.of(["Walls::*", "$program::driver"])
    assert "walls::stress" in selected
    assert "flow::stress" not in selected
    assert [scope.qualified for scope in selected.within(parse_fortran(text))] == ["walls::stress", "$program::driver"]
    assert "flow::stress" in selected.with_(["flow::*"])


CONFIGURED = """module numerics
contains
  subroutine selected(a)
    real(KIND_OF_REAL) :: a(:)
    integer :: i
    !$omp parallel do
    do i = 1, size(a)
      a(i) = a(i) + SHIFT
    end do
    !$omp end parallel do
  end subroutine selected
  subroutine other(a)
    real(KIND_OF_REAL) :: a(:)
    integer :: i
    !$omp parallel do
    do i = 1, size(a)
#include "body.inc"
    end do
    !$omp end parallel do
  end subroutine other
end module numerics
"""


def test_sources_are_preprocessed_and_only_selected_procedures_lose_their_directives(tmp_path):
    fortran = shutil.which("gfortran")
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")
    source = tmp_path / "numerics.F90"
    source.write_text(CONFIGURED)
    (tmp_path / "body.inc").write_text("      a(i) = 2 * a(i)\n")
    record = configure_sources([source], ["numerics::selected"], tmp_path / "configured", fortran=fortran,
                               defines=["KIND_OF_REAL=8", "SHIFT=1.5d0"])
    item, = record["sources"]
    assert item["original"]["path"] == str(source)
    prepared = Path(item["prepared"]["path"])
    assert prepared.parent == tmp_path / "configured"
    text = prepared.read_text()
    # Macros and includes are expanded; the original is untouched.
    assert "real(8) :: a(:)" in text
    assert "a(i) = a(i) + 1.5d0" in text
    assert "a(i) = 2 * a(i)" in text
    assert source.read_text() == CONFIGURED
    # Line numbers of the selected procedure are kept: its directives become empty lines.
    selected, other = text.split("subroutine other", 1)
    assert "!$omp" not in selected
    assert other.count("!$omp") == 2
    assert [row["procedure"] for row in item["serialized_directives"]] == ["numerics::selected"] * 2
    assert record["procedures"] == ["numerics::selected"]
    with pytest.raises(FileExistsError):
        configure_sources([source], [], tmp_path / "configured", fortran=fortran)


HALO = """module halo
integer :: nx
contains
subroutine wrap(a)
real(8),intent(inout)::a(-1:)
integer::i
do i=1,2
a(nx+i)=a(i)
enddo
end subroutine
end module
"""


def test_an_entry_checks_what_the_loop_bounds_do_not_show(tmp_path):
    source = tmp_path / "halo.f90"
    source.write_text(HALO)
    exported = export_resident_entries([source], ["halo::wrap"], tmp_path / "exported")
    entry, = pass_scalars_by_value(exported, tmp_path / "values")["entries"]
    # Whether the copied cells meet depends on nx, which the bounds do not constrain. The entry is
    # compiled for the values of nx for which they do not, and declines the others.
    report = compile_resident_entry(entry["input_path"], entry["entry"], tmp_path / "entry")
    assert all(region["gpu_available"] for region in report["scoped"]["region_execution"])
    condition, = report["scoped"]["conditions"]
    assert "nx" in condition
    text = (tmp_path / "entry/shared_entry.cu").read_text()
    assert f"if (!{condition}) return FORT_SCOPE_DECLINED;" in text
