"""
Nests that name arrays a configuration does not carry run on the device with the
native values.
"""

import pytest

from compiler.tests.resident_absent_support import HEAT, MAIN, PROCEDURES
from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)

pytestmark = pytest.mark.cuda


def test_nests_run_on_device_without_arrays_their_conditions_leave_out(
    tmp_path,
    resident_builder,
):
    prepared, binaries = build_programs(
        tmp_path, resident_builder, (HEAT,), {"heating": MAIN}, PROCEDURES
    )
    assert not prepared["selection"]["rejected"]

    for mode in ("cold", "warm"):
        values, trace = run_program(
            binaries["heating"], mode, FORT_RUNTIME_TRACE="1", cwd=tmp_path
        )
        assert (
            values
            == run_program(
                binaries["heating-native"], mode, cwd=tmp_path
            ).output
        )

        # The step runs on the device with and without the arrays: five times
        # two nests, and nothing comes back before the program asks for the
        # field.
        assert count_launches(trace) == 10
        assert not any("is kept on the device anew" in line for line in trace)
