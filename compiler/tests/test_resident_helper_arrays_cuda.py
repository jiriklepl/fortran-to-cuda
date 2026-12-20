"""
Helpers that are handed arrays with lower bounds of their own, at run time: the
values are the native ones.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_program,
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

    values, trace = run_program(
        binaries["graded"], FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert values == run_program(binaries["graded-native"], cwd=tmp_path).output
    assert count_launches(trace) == 1
