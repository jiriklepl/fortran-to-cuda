"""
An automatic array with a DIMENSION attribute at run time: its storage lives
on while the calls have its bounds.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_automatic_arrays import STEP

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "automatic_arrays/stepping.f90"


def test_array_is_released_only_where_bounds_change(tmp_path, resident_builder):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (STEP,),
        {"stepping": MAIN},
        ("steps::step",),
        minimum_nests=2,
    )
    assert [record["array"] for record in prepared["automatic"]] == ["f"]

    device, native = run_twins(binaries, "stepping", tmp_path)
    assert device.output == native.output

    # Six steps launch two nests for each of three columns.
    assert count_launches(device.trace) == 6 * 3 * 2

    # The field and the array get device storage once, and the array anew where
    # the size changes from 40 to 24 and from 24 to 32: the old storage goes
    # first.
    kinds = [
        kind
        for line in device.trace
        for kind in ("allocate", "retire")
        if count_events([line], kind)
    ]
    assert kinds == ["allocate"] * 2 + ["retire", "allocate"] * 2
