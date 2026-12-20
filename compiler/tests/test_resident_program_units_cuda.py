"""
A solver in one main program and one external routine runs resident and writes
what its native build writes.
"""

import pytest

from compiler.tests.resident_application_support import (
    RELAX,
    RELAX_SELECTION,
    build_programs,
    count_launches,
    run_field,
)

pytestmark = pytest.mark.cuda


def test_time_loop_of_main_program_runs_its_nests_on_device(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path, resident_builder, (), {"relax": RELAX}, RELAX_SELECTION
    )

    native_output, _, native_field = run_field(
        binaries["relax-native"], tmp_path / "relax-native", 96, 40
    )
    output, trace, field = run_field(
        binaries["relax"], tmp_path / "relax", 96, 40, FORT_RUNTIME_TRACE="1"
    )
    assert len(field) == 98 * 98 * 8
    assert field == native_field

    # The largest change of a sweep and the largest value come back from the
    # device digit for digit.
    assert output == native_output
    assert output.count("change") == 4
    launches = count_launches(trace)

    # Per sweep: the stencil, the partial maxima and the copy; four times the
    # scaling and its maximum.
    assert launches == 3 * 40 + 2 * 4

    # Inside the loop only partial results come back, except at every tenth
    # sweep, where a host statement sets one cell: it gets the two fields it
    # names, and the device takes the changed one back before the next nest.
    # After the last launch the field the device changed since is downloaded
    # once more.
    events = [
        line
        for line in trace
        if line.startswith(
            (
                "FORT_SCOPED launch ",
                "FORT_SCOPED graph_kernel ",
                "FORT_SCOPED download ",
            )
        )
    ]
    large = [
        index
        for index, line in enumerate(events)
        if line.startswith("FORT_SCOPED download ")
        and int(line.split("bytes=")[1].split()[0]) > 256 * 8
    ]
    assert len(large) == 4 * 2 + 1
    assert large[-1] == len(events) - 1
