"""
A WHERE statement in a selected routine is a nest like an array
assignment, and a nest may set the scalars of the BLOCK construct it stands in:
the device runs both.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

MASKED = RESIDENT / "masked_assignments/masked/masked.f90"

MAIN = RESIDENT / "masked_assignments/masked/main.f90"


def test_where_statement_in_selected_routine_is_nest(tmp_path):
    result, _ = prepare_sources(tmp_path, (MASKED,), ("masked::step",))

    # Both nests are entries, and no host statement takes an array.
    assert (result["selection"]["entries"], result["audit"]) == (1, [])
    assert result["selection"]["nests"] == 2


@pytest.mark.cuda
def test_where_statement_runs_on_device(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (MASKED,),
        {"main": MAIN},
        ("masked::step",),
        minimum_nests=2,
    )

    output, trace = run_program(
        binaries["main"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["main-native"], cwd=tmp_path).output

    # q comes back once, for the print after the stay.
    assert count_events(trace, "download") == 1


BLOCKS = RESIDENT / "masked_assignments/blocks/blocks.f90"


def test_nest_that_sets_scalars_of_block_around_it_is_entry(
    tmp_path,
):
    result, _ = prepare_sources(tmp_path, (BLOCKS,), ("blocks::smooth",))

    # The block's own scalars are private to the nest, as the routine's own
    # would be.
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


BLOCKS_MAIN = RESIDENT / "masked_assignments/blocks/main.f90"


@pytest.mark.cuda
def test_nest_that_sets_scalars_of_block_around_it_runs_on_device(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (BLOCKS,),
        {"main": BLOCKS_MAIN},
        ("blocks::smooth",),
        minimum_nests=1,
    )
    device = run_program(binaries["main"], cwd=tmp_path, FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["main-native"], cwd=tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 1
