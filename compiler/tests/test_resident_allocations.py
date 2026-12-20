"""
An ALLOCATE that takes its type and shape from an array the device keeps reads
none of its values.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

MOLDS = RESIDENT / "allocations/molds.f90"

MAIN = RESIDENT / "allocations/main.f90"


def test_allocation_after_shape_of_kept_array_reads_none_of_it(
    tmp_path,
):
    result, _ = prepare_sources(tmp_path, (MOLDS,), ("molds::step",))

    # MOLD takes the type and the shape of a; SOURCE takes its values as well.
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [("ALLOCATE(c, SOURCE = a)", ["a"])]


@pytest.mark.cuda
def test_allocation_after_shape_of_kept_array_leaves_it_on_device(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (MOLDS,),
        {"main": MAIN},
        ("molds::step",),
        minimum_nests=2,
    )

    output, trace = run_program(
        binaries["main"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["main-native"], cwd=tmp_path).output

    # a comes back for SOURCE, and b, which the device computes, for the print.
    # c the host made itself, and the device only reads it.
    assert count_events(trace, "download") == 2
