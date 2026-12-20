"""
The index check of a tuple under conditions, at run time: built with bounds
checks, the check reads no index value that the nest does not reach, and the
values are the native program's.
"""

import pytest

from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_index_reach import (
    FIRST_TWO,
    FIRST_TWO_READ,
    KEYED,
    REACHES,
)
from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
)

pytestmark = pytest.mark.cuda

# Bounds checks stop a program that reads an element outside its array.
CHECKED_BOUNDS = (
    "-O0",
    "-fcheck=all",
    "-fopenmp",
    "-ffree-line-length-none",
    "-g",
)

# Two index values, for the first two iterations of four.
FIRST_TWO_MAIN = (RESIDENT / "index_reach/first_two_main.f90").read_text()

# The points read the cells that no point writes.
FIRST_TWO_READ_MAIN = (
    RESIDENT / "index_reach/first_two_read_main.f90"
).read_text()


@pytest.mark.parametrize(
    ("source", "program", "routine"),
    [
        (FIRST_TWO, FIRST_TWO_MAIN, "m::step"),
        (FIRST_TWO_READ, FIRST_TWO_READ_MAIN, "m::fill"),
    ],
    ids=["a tuple written", "a tuple only read"],
)
def test_check_reads_no_index_value_that_nest_does_not_reach(
    tmp_path, source, program, routine, resident_builder
):
    # The last two iterations have no index values: the check skips them as
    # the nest does, and the nest runs on the device.
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        source,
        program,
        routine,
        fortran_options=CHECKED_BOUNDS,
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


# The first call skips the elements of index value 0, and the second names
# element 1 twice in the iterations that it does not skip.
SKIPPING_MAIN = (RESIDENT / "index_reach/skipping_main.f90").read_text()


def test_skipped_index_value_runs_on_device_and_reached_duplicate_on_host(
    tmp_path,
    resident_builder,
):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        REACHES["an index value that names no element"].source,
        SKIPPING_MAIN,
        "m::step",
        fortran_options=CHECKED_BOUNDS,
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


# The first call reaches no tuple, and the second, after the host clears the
# flag, names element 1 twice.
FLAGGED_MAIN = (RESIDENT / "index_reach/flagged_main.f90").read_text()


def test_check_runs_again_after_host_changes_logical_condition(
    tmp_path, resident_builder
):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        KEYED["a logical scalar"].source,
        FLAGGED_MAIN,
        "m::step",
    )
    assert device.output == native.output

    # Only the first call runs on the device: a check kept from it would let
    # the second launch too.
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])
