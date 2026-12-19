"""
A nest that writes an array through index values, at run time: the values are
the native program's, on the device where the nest leaves what its index check
reads and on the host where it changes it.
"""

from textwrap import dedent

import pytest

from compiler.tests.test_resident_index_reads_cuda import (
    build_and_run,
    list_launches,
)
from compiler.tests.test_resident_index_writes import (
    CHANGES,
    HALVED,
    HALVED_BY_CALL,
    KEPT,
    KEYED,
    SELECTED,
    SET_BEFORE,
)

pytestmark = pytest.mark.cuda

# Four zeros, and index values that name each element once.
STEPPING = dedent("""\
    program stepping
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
    """)


@pytest.mark.parametrize(
    ("source", "launches"),
    [
        (KEPT["nothing"].source, 1),
        (CHANGES["the index array"], 0),
        (SET_BEFORE, 1),
    ],
    ids=["reading the index array", "changing it", "changing it before"],
)
def test_index_writes_keep_native_values(
    tmp_path, source, launches, resident_builder
):
    # The nest that changes the index values names element 1 four times, while a
    # check before it would see each element named once.
    # Split from the nest that sets them, the nest checks them after it: the
    # first nest runs on the device, the second on the host.
    device, native = build_and_run(
        tmp_path, resident_builder, source, STEPPING, "m::step"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == launches, "\n".join(
        device.trace[-40:]
    )


# Point i adds to the cells from 2i + 1 on, as many as it has.
# Each starts with one, and the nest gives it 3 more: then each two points
# next to each other add to two cells together.
BOUNDING = dedent("""\
    program bounding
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
    """)


def test_nest_changing_its_loop_bound_keeps_native_values(
    tmp_path, resident_builder
):
    # A check before the nest would see the cells of each point apart.
    # The loop over the cells of a point stays on the host too: as an entry of
    # its own, its check would run again at each point.
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        CHANGES["the field of a loop bound"],
        BOUNDING,
        "m::step",
    )
    assert device.output == native.output
    assert not list_launches(device.trace)


# Points 2m - 1 and 2m add to cell m + 2.
# The first flag is set for the even points only, so that each point that it
# chooses has a cell of its own; the second for all, so that two points add to
# each cell.
SELECTING = dedent("""\
    program selecting
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(n / 2 + 2))
    do i = 1, n
      points(i)%xi = (i + 1) / 2 + 2
      points(i)%left = 0
      points(i)%many = 0
      points(i)%flags = [merge(1, 0, mod(i, 2) == 0), 1]
    end do
    v = 0
    !$fort enter
    sel = 1
    call fill()
    sel = 2
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    print '(a, f8.1)', 'v(3): ', v(3)
    !$fort close
    end program
    """)


def test_check_of_writes_runs_again_where_scalar_of_condition_changes(
    tmp_path,
    resident_builder,
):
    # The first call runs on the device, and the second, whose points share
    # cells, on the host.
    device, native = build_and_run(
        tmp_path, resident_builder, SELECTED, SELECTING, "walls::fill"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


# In the first call point i has the left 2i + 1, whose half the nest makes i:
# it adds to cell 2i.
# In the second call it has the left i + 1: points 2m - 1 and 2m add to cell
# 2m.
HALVING = dedent("""\
    program halving
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n))
    do i = 1, n
      points(i)%xi = 0
      points(i)%left = 2 * i + 1
      points(i)%many = 0
      points(i)%flags = 0
    end do
    v = 0
    !$fort enter
    call fill()
    !$fort leave
    points%left = [(i + 1, i = 1, n)]
    !$fort enter
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    print '(a, f8.1)', 'v(2): ', v(2)
    !$fort close
    end program
    """)


def test_check_of_writes_marks_cells_of_converted_forwarded_scalar(
    tmp_path, resident_builder
):
    # A check of the unconverted values would find the left 2n + 1 past the end
    # of the cells in the first call, and no two points sharing a cell in the
    # second.
    device, native = build_and_run(
        tmp_path, resident_builder, HALVED, HALVING, "walls::fill"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])


# Point i has the cell i, which the nest halves: points 2m - 1 and 2m add to
# cell m.
SHARING = dedent("""\
    program sharing
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(n))
    do i = 1, n
      points(i)%xi = i
      points(i)%left = 0
      points(i)%many = 0
      points(i)%flags = 0
    end do
    v = 0
    !$fort enter
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    print '(a, f8.1)', 'v(1): ', v(1)
    !$fort close
    end program
    """)


def test_nest_changing_forwarded_scalar_by_call_keeps_native_values(
    tmp_path, resident_builder
):
    # A check of the cells before the CALL would see each point apart.
    device, native = build_and_run(
        tmp_path, resident_builder, HALVED_BY_CALL, SHARING, "walls::fill"
    )
    assert device.output == native.output
    assert not list_launches(device.trace)


# Point i adds to the cells from 2i + 1 on, as many as the first count says: in
# the first call to one, and in the second to three, so that each two points
# next to each other add to one cell.
COUNTING = dedent("""\
    program counting
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n + 8))
    do i = 1, n
      points(i)%xi = 2 * i
      points(i)%left = 0
      points(i)%many = 0
      points(i)%flags = 0
    end do
    v = 0
    !$fort enter
    counts = 1
    call fill()
    counts(1) = 3
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    print '(a, f8.1)', 'v(5): ', v(5)
    !$fort close
    end program
    """)


def test_check_of_writes_runs_again_where_element_passed_as_value_changes(
    tmp_path,
    resident_builder,
):
    # The first call runs on the device, and the second on the host.
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        KEYED["an element in a loop bound"].source,
        COUNTING,
        "walls::fill",
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 1, "\n".join(device.trace[-40:])
