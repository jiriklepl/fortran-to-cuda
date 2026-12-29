"""Preserve whole-array assignment to allocatable polymorphic variables."""

import pytest

from compiler.resident.array_statements import lower_array_statements
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

CASES = RESIDENT / "array_statements/polymorphic"
SOURCE = CASES / "work.f90"
MAIN = CASES / "main.f90"
ROUTINES = ("work::step",)


def test_polymorphic_assignments_stay_whole_and_numeric_assignment_lowers(
    tmp_path,
):
    project, texts = prepare_sources(tmp_path, [SOURCE], ROUTINES)
    numeric, *kept = project["array_statements"]
    assert numeric["lowered"]
    assert len(kept) == 7
    for record in kept:
        assert "polymorphic" in record["reason"]
    for target in ("q", "p"):
        assert f"{target}(fort_arr" not in texts["work.f90"]


def test_assignment_keeps_shape_type_values_and_defined_assignment(tmp_path):
    source = SOURCE.read_text()
    rewritten, _ = lower_array_statements(source, ROUTINES)
    native, prepared = run_before_and_after(tmp_path, source, MAIN, rewritten)
    assert prepared == native
    assert " ".join(native) == (
        "integer 2 2 3 base 2 6 7 real 2 4 5 child 2 8 10 9 11 "
        "integer 1 2 base 1 6 base 2 -2 -3"
    )


@pytest.mark.cuda
def test_polymorphic_assignment_reads_numeric_entry_result(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, [SOURCE], {"main": MAIN}, ROUTINES
    )
    check_queue_modes(binaries, "main", tmp_path, launches=1)
