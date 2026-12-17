"""
A nest that writes an array through index values, at run time: the values are
the native program's, on the device where the nest leaves what its index check
reads and on the host where it changes it.
"""

import pytest

from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
)
from compiler.tests.test_resident_index_writes import (
    CHANGES,
    KEPT,
    SET_BEFORE,
)

pytestmark = pytest.mark.cuda

# Four zeros, and index values that name each element once.
STEPPING = """program stepping
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
allocate(a(4), idx(4), jdx(4))
a = 0
idx = [1, 2, 3, 4]
jdx = 0
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
print '(4i4)', idx
!$fort close
end program
"""


@pytest.mark.parametrize(
    ("source", "launches"),
    [
        (KEPT["nothing"].source, 1),
        (CHANGES["the index array"], 0),
        (SET_BEFORE, 1),
    ],
    ids=["reading the index array", "changing it", "changing it before"],
)
def test_index_writes_keep_native_values(tmp_path, source, launches):
    # The nest that changes the index values names element 1 four times, while a
    # check before it would see each element named once.
    # Split from the nest that sets them, the nest checks them after it: the
    # first nest runs on the device, the second on the host.
    device, native = build_and_run(tmp_path, source, STEPPING, "m::step")
    assert device.output == native.output
    assert len(list_launches(device.trace)) == launches, "\n".join(
        device.trace[-40:]
    )


# Point i adds to the cells from 2i + 1 on, as many as it has.
# Each starts with one, and the nest gives it 3 more: then each two points
# next to each other add to two cells together.
BOUNDING = """program bounding
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
integer :: i, n
n = 10000
allocate(points(n), v(2 * n + 8), a(1), idx(1), jdx(1))
do i = 1, n
  points(i)%xi = 2 * i
  points(i)%many = 1
  points(i)%flags = 0
end do
v = 0
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, i0)', 'sum of many: ', sum(points%many)
!$fort close
end program
"""


def test_nest_changing_its_loop_bound_keeps_native_values(tmp_path):
    # A check before the nest would see the cells of each point apart.
    # The loop over the cells of a point runs as an entry of its own, at each
    # point, after the host has changed its bound.
    device, native = build_and_run(
        tmp_path, CHANGES["the field of a loop bound"], BOUNDING, "m::step"
    )
    assert device.output == native.output
