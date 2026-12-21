"""
Sums into array elements at run time: the device's values are the native
program's.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.resident_element_sums_support import MAIN, SUMS_SOURCE

pytestmark = pytest.mark.cuda


def test_profile_summed_through_partial_sums_is_native_one(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SUMS_SOURCE,),
        {"summing": MAIN},
        ("sums::exchange",),
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["summing"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )

    # Every sum of the terms is exact: its order does not show.
    profiles = [
        [float(value) for value in line.split()[2:]]
        for line in values.splitlines()[:4]
    ]
    assert len(values.splitlines()) == 5
    assert all(
        sum(later) > sum(earlier) > 0
        for earlier, later in zip(profiles, profiles[1:], strict=False)
    )
    assert (
        values == run_program(binaries["summing-native"], cwd=tmp_path).output
    )

    assert count_launches(trace) > 0
