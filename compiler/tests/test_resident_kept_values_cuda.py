"""
A sum that only nests use, at run time: the values are the native ones and
the sum does not come to the host.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    run_program,
)
from compiler.tests.resident_kept_values_support import KEPT_SOURCE, MAIN

pytestmark = pytest.mark.cuda


def test_kept_sum_comes_to_host_only_where_host_code_names_it(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (KEPT_SOURCE,),
        {"keeping": MAIN},
        ("kept::fix", "kept::grow"),
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["keeping"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert (
        values == run_program(binaries["keeping-native"], cwd=tmp_path).output
    )

    # Five calls take the mean; one stores it on the host, which is the one time
    # it comes back while the values stay on the device.
    # Leaving brings back the field, and with it what the routine keeps there:
    # the mean and the final values of its sum.
    sizes = [
        int(part.split("=")[1])
        for line in trace
        if line.startswith("FORT_SCOPED download ")
        for part in line.split()
        if part.startswith("bytes=")
    ]
    field = 8 * 8 * 6 * 4
    assert sizes[0] == 8
    assert sorted(sizes[1:]) == [8, field, field]
