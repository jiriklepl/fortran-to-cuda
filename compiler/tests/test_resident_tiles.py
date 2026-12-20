"""
A nest written in tiles without an OpenMP directive becomes one entry over its
points, while its tiles cover them.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

TILED = RESIDENT / "tiles/tiled.f90"

MAIN = RESIDENT / "tiles/run.f90"


def test_tiled_nest_without_directive_is_one_entry_that_runs_only_while_its_tiles_cover_points(
    tmp_path,
):
    prepared, texts = prepare_sources(
        tmp_path, (TILED,), ("tiled::differences",)
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    text = texts["tiled.f90"]

    # A step that is not positive, or a last tile whose end is no INTEGER,
    # leaves the nest to its original statements rather than stopping a program
    # that is right.
    assert "fort_resident = int(tn,kind=c_int64_t) > 0_c_int64_t\n" in text
    assert "error stop" not in text


@pytest.mark.cuda
def test_tiled_nest_runs_on_device_and_its_original_statements_where_step_is_not_positive(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (TILED,),
        {"run": MAIN},
        ("tiled::differences",),
        minimum_nests=1,
    )

    output, trace = run_program(
        binaries["run"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert output == run_program(binaries["run-native"], cwd=tmp_path).output

    # The first call runs on the device; the second, with no tile to run, runs
    # the original statements.
    assert count_launches(trace) == 1
