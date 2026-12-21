"""
Arrays that an object holds as allocatable components, at run time: the values
are the native program's.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.resident_components_support import (
    MAIN,
    PROCEDURES,
    PROFILING_SOURCE,
)

pytestmark = pytest.mark.cuda


def test_profiles_kept_in_arrays_of_object_are_native_ones(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (PROFILING_SOURCE,),
        {"profiled": MAIN},
        PROCEDURES,
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["profiled"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert len(values.splitlines()) == 4
    assert (
        values == run_program(binaries["profiled-native"], cwd=tmp_path).output
    )

    # Four steps of the field and of its two sums over the planes run on the
    # device.
    assert count_launches(trace) >= 8
