"""
Helpers that are handed arrays with lower bounds of their own, at run time: the
values are the native ones.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_twins,
)
from compiler.tests.resident_helper_arrays_support import (
    GRADS,
    MAIN,
    POINTS,
    POINTS_MAIN,
)

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    ("routines", "program", "selected"),
    [
        (GRADS, MAIN, "grads::sums"),
        (POINTS, POINTS_MAIN, "grads::subgridstresses"),
    ],
)
def test_helper_reads_elements_of_array_it_is_handed(
    tmp_path, routines, program, selected, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (routines,),
        {"graded": program},
        (selected,),
    )
    assert not prepared["selection"]["rejected"]

    device, native = run_twins(binaries, "graded", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 1
