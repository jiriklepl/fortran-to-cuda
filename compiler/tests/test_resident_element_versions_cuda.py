"""
A nest that hands elements of an array of derived type to a routine, at run
time: the values are the native program's.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_element_versions import (
    SHAPES_SOURCE,
    USER_SOURCE,
)

pytestmark = pytest.mark.cuda

# Points that read a field in an order of their own, and the samples they take.
MAIN = RESIDENT / "element_versions/sampling.f90"


def test_samples_that_routine_takes_of_each_element_are_native_ones(
    tmp_path,
    resident_builder,
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (
            SHAPES_SOURCE,
            USER_SOURCE,
        ),
        {"sampling": MAIN},
        ("user::sample",),
    )
    assert not prepared["selection"]["rejected"]

    values, trace = run_program(
        binaries["sampling"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert (
        values == run_program(binaries["sampling-native"], cwd=tmp_path).output
    )
    assert len(values.split()) == 7

    # The nest runs on the device.
    assert count_launches(trace)
