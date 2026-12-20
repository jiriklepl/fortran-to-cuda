"""
A nest over a list may ask for the list's extent and bounds: SIZE, LBOUND and
UBOUND along its one axis.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

SCATTER_SOURCE = RESIDENT / "list_inquiries/scatter.f90"
SCATTER = SCATTER_SOURCE.read_text()

MAIN = RESIDENT / "list_inquiries/main.f90"


@pytest.mark.parametrize(
    "bounds", ["1, size(up)", "1, size(up, 1)", "lbound(up, 1), ubound(up, 1)"]
)
def test_nest_over_list_that_asks_for_its_bounds_is_entry(tmp_path, bounds):
    result, _ = prepare_sources(
        tmp_path,
        {
            "scatter.f90": SCATTER.replace(
                "lbound(up, 1), ubound(up, 1)", bounds
            )
        },
        ("work::scatter",),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_bounds_of_list_that_starts_at_zero_reach_device(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SCATTER_SOURCE,),
        {"main": MAIN},
        ("work::scatter",),
        minimum_nests=1,
    )
    device = run_program(binaries["main"], cwd=tmp_path, FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["main-native"], cwd=tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 1
