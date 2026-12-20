"""
A nest that writes an array through index values is an entry whose call first
makes the index check, only where the nest leaves what the check reads as it
is: the check runs before the nest.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.test_resident_index_reads import (
    prepare_source,
    read_entries,
)


def assert_nest_stays_on_host(prepared, tmp_path):
    """
    Require the nest prepared in ``tmp_path`` to stay on the host, for a
    possible conflict between its iterations.

    A loop inside the nest may be an entry of its own.
    """
    selection = prepared["selection"]
    (refused,) = [*selection["rejected"], *selection.get("descended", ())]
    assert "possible loop-carried conflict" in refused["reason"]
    assert all(
        "alternative_of" in entry["entry_nests"]
        for entry in read_entries(tmp_path)
    )


# Each iteration adds to the element that its index value names.
STEP = dedent("""\
    module m
    implicit none
    type point
      integer :: xi, many, flags(2)
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    integer, allocatable :: sel(:)
    integer :: counts(2)
    contains
    pure subroutine reset(k)
      integer, intent(inout) :: k
      k = 1
    end subroutine
    pure subroutine reset_at(k, i)
      integer, intent(inout) :: k(:)
      integer, intent(in) :: i
      k(i) = 1
    end subroutine
    pure subroutine weigh(k, x)
      integer, intent(in) :: k
      real(8), intent(out) :: x
      x = k
    end subroutine
    subroutine step(a, idx, jdx)
      real(8), intent(inout) :: a(:)
      integer, intent(inout){target} :: idx(:), jdx(:)
      integer :: i, j, k
      real(8) :: x
    {body}end subroutine
    end module
    """)


def write_step(body, target=""):
    """Write ``STEP`` with ``body`` and the attribute ``target``."""
    return STEP.format(body=body, target=target)


# What the nest changes of what its check reads, before it writes through it.
CHANGES = {
    "the index array": write_step("""\
  do i = 1, 4
    idx(i) = 1
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "the index array by an ASSOCIATE name": write_step("""\
  associate (w => idx)
  do i = 1, 4
    w(i) = 1
    a(idx(i)) = a(idx(i)) + 1
  end do
  end associate
"""),
    "the index array that an ASSOCIATE name reads": write_step("""\
  associate (w => idx)
  do i = 1, 4
    idx(i) = 1
    a(w(i)) = a(w(i)) + 1
  end do
  end associate
"""),
    "another dummy argument with the TARGET attribute": write_step(
        """\
  do i = 1, 4
    jdx(i) = 1
    a(idx(i)) = a(idx(i)) + 1
  end do
""",
        target=", target",
    ),
    "an index value by a CALL": write_step("""\
  do i = 1, 4
    call reset(idx(i))
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "the index array by a CALL": write_step("""\
  do i = 1, 4
    call reset_at(idx, i)
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "the value of a forwarded scalar by a CALL": write_step("""\
  do i = 1, 4
    call reset(idx(i))
    k = idx(i)
    a(k) = a(k) + 1
  end do
"""),
    "the index field": write_step("""\
  do i = 1, size(points)
    points(i)%xi = 1
    v(points(i)%xi) = v(points(i)%xi) + 1.0d0
  end do
"""),
    "the field of the condition": write_step("""\
  do i = 1, size(points)
    points(i)%flags(1) = 1
    if (points(i)%flags(1) == 1) then
      v(points(i)%xi) = v(points(i)%xi) + 1.0d0
    end if
  end do
"""),
    "an array that the condition reads": write_step("""\
  do i = 1, size(points)
    sel(i) = 2
    if (points(i)%flags(sel(i)) == 1) then
      v(points(i)%xi) = v(points(i)%xi) + 1.0d0
    end if
  end do
"""),
    "the field of a loop bound": write_step("""\
  do i = 1, size(points)
    points(i)%many = points(i)%many + 3
    do j = 1, points(i)%many
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
}


@pytest.mark.parametrize("source", CHANGES.values(), ids=list(CHANGES))
def test_nest_changing_what_its_check_reads_stays_on_host(tmp_path, source):
    # The check before the nest would certify the values from before it.
    # A loop inside the nest may be an entry, which the host calls in each of
    # the nest's iterations, after what the iteration changed.
    assert_nest_stays_on_host(
        prepare_source(tmp_path, source, "m::step"), tmp_path
    )


# One nest sets the index values, the next one writes through them.
SET_BEFORE = write_step("""\
  do i = 1, 4
    idx(i) = 1
  end do
  do i = 1, 4
    a(idx(i)) = a(idx(i)) + 1
  end do
""")


def test_nests_of_entry_changing_what_its_check_reads_are_split(tmp_path):
    # Joined, the check before both nests would certify the values from before
    # the first.
    # Each nest is an entry of its own, whose check runs after the first.
    prepared = prepare_source(tmp_path, SET_BEFORE, "m::step")
    assert prepared["selection"]["entries"] == 2
    assert [
        (
            entry["entry_nests"]["written_resources"],
            [
                checked_tuple["index_resources"]
                for checked_tuple in entry["entry_nests"]["checked_tuples"]
            ],
        )
        for entry in read_entries(tmp_path)
    ] == [
        (["argument::idx"], []),
        (["argument::a"], [["argument::idx"]]),
    ]


# Each point writes the cell 3 on from its own, through a private array that
# the iteration sets.
PRIVATE_OFFSET = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    contains
    subroutine fill()
      integer :: i
      integer :: offset(1)
      offset = 0
      do i = 1, size(points)
        offset(1) = 3
        v(points(i)%xi + offset(1)) = 1.0d0
      end do
    end subroutine
    end module
    """)


def test_write_through_element_that_nest_sets_stays_on_host(tmp_path):
    # The entry is not passed the element, and the check would key the host's
    # value from before the nest.
    assert_nest_stays_on_host(
        prepare_source(tmp_path, PRIVATE_OFFSET, "walls::fill"), tmp_path
    )


class Kept(NamedTuple):
    """A nest that leaves what its check reads, and the tuple it checks."""

    source: str
    indices: list[str]


# What the nest may change beside what its check reads.
KEPT = {
    "nothing": Kept(
        write_step("""\
  do i = 1, 4
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        ["idx(i)"],
    ),
    # A dummy argument without the POINTER and TARGET attributes that the
    # routine changes is the storage of no other name.
    "another dummy argument": Kept(
        write_step("""\
  do i = 1, 4
    jdx(i) = 1
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        ["idx(i)"],
    ),
    "another field": Kept(
        write_step("""\
  do i = 1, size(points)
    points(i)%many = 1
    v(points(i)%xi) = v(points(i)%xi) + 1.0d0
  end do
"""),
        ["points(i) % xi"],
    ),
    # The entry is passed the element as a value, and binds no part of
    # ``counts``.
    "an element in a loop bound": Kept(
        write_step("""\
  do i = 1, size(points)
    do j = 1, counts(1)
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
        ["points(i) % xi + j"],
    ),
    # A CALL that passes a forwarded scalar to an INTENT(IN) dummy argument
    # leaves it as its assignment set it.
    "a forwarded scalar that a CALL reads": Kept(
        write_step("""\
  do i = 1, size(points)
    k = points(i)%xi
    call weigh(k, x)
    v(k) = x
  end do
"""),
        ["int(points(i) % xi, kind(k))"],
    ),
}


@pytest.mark.parametrize("kept", KEPT.values(), ids=list(KEPT))
def test_nest_leaving_what_its_check_reads_is_checked(tmp_path, kept):
    prepared = prepare_source(tmp_path, kept.source, "m::step")
    assert prepared["selection"]["entries"] == 1
    (entry,) = read_entries(tmp_path)
    assert [
        checked_tuple["indices"]
        for checked_tuple in entry["entry_nests"]["checked_tuples"]
    ] == [kept.indices]


# Each point adds to the cells that its fields name, where the nest only writes
# through index values.
WALLS = dedent("""\
    module walls
    implicit none
    type point
      integer :: xi, left, many
      integer :: flags(2)
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    real(8), parameter :: half = 0.5d0
    integer :: sel, counts(2)
    real(8) :: reach, reaches(2)
    contains
    pure subroutine halve(k)
      integer, intent(inout) :: k
      k = (k + 1) / 2
    end subroutine
    subroutine fill()
      integer :: i, j, k
    {body}end subroutine
    end module
    """)


def write_walls(body):
    """Write ``WALLS`` with ``body``."""
    return WALLS.format(body=body)


# The point adds only where the flag that an integer scalar chooses is set.
SELECTED = write_walls("""\
  do i = 1, size(points)
    if (points(i)%flags(sel) == 1) then
      v(points(i)%xi) = v(points(i)%xi) + 1.0d0
    end if
  end do
""")

# The point adds to twice the half of its left, which an integer scalar keeps
# the whole part of.
HALVED = write_walls("""\
  do i = 1, size(points)
    k = points(i)%left * half
    v(2 * k) = v(2 * k) + 1.0d0
  end do
""")

# The point adds to the cell that a CALL makes of its own.
HALVED_BY_CALL = write_walls("""\
  do i = 1, size(points)
    k = points(i)%xi
    call halve(k)
    v(k) = v(k) + 1.0d0
  end do
""")


class Keyed(NamedTuple):
    """A nest, and what the key of the check of its writes holds."""

    source: str

    # The scalars, and the arrays and fields.
    values: list[str]
    index_resources: list[str]


# What the check reads beside the subscripts, and the key holds.
KEYED = {
    "an integer scalar in a condition": Keyed(
        SELECTED, ["sel"], ["walls::points%flags", "walls::points%xi"]
    ),
    "a field in a loop bound": Keyed(
        write_walls("""\
  do i = 1, size(points)
    do j = 1, points(i)%many
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
        [],
        ["walls::points%many", "walls::points%xi"],
    ),
    # The entry is passed the element as a value, and binds no part of
    # ``counts``.
    "an element in a loop bound": Keyed(
        write_walls("""\
  do i = 1, size(points)
    do j = 1, counts(1)
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
        ["counts(1)"],
        ["walls::counts", "walls::points%xi"],
    ),
}


@pytest.mark.parametrize("keyed", KEYED.values(), ids=list(KEYED))
def test_what_check_of_writes_reads_is_keyed(tmp_path, keyed):
    # The check runs again where one of them changes.
    prepare_source(tmp_path, keyed.source, "walls::fill")
    (entry,) = read_entries(tmp_path)
    assert [
        (checked_tuple["values"], checked_tuple["index_resources"])
        for checked_tuple in entry["entry_nests"]["checked_tuples"]
    ] == [(keyed.values, keyed.index_resources)]


# Nests whose check of their writes would read what no key holds, or another
# value than the nest reads.
UNCHECKED = {
    "a real scalar in a loop bound": write_walls("""\
  do i = 1, size(points)
    do j = 1, nint(reach)
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
    "a real element in a loop bound": write_walls("""\
  do i = 1, size(points)
    do j = 1, nint(reaches(1))
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
    "a name that a BLOCK construct declares": write_walls("""\
  block
    real(8) :: k
    k = reach
    do i = 1, size(points)
      v(points(i)%xi + nint(k)) = v(points(i)%xi + nint(k)) + 1.0d0
    end do
  end block
"""),
    "a forwarded scalar in a loop bound": write_walls("""\
  do i = 1, size(points)
    k = points(i)%many
    do j = 1, k
      v(points(i)%xi + j) = v(points(i)%xi + j) + 1.0d0
    end do
  end do
"""),
    "a forwarded scalar that a CALL changes": HALVED_BY_CALL,
    "two assignments to same scalar": write_walls("""\
  do i = 1, size(points)
    k = points(i)%xi
    k = points(i)%left
    v(k) = v(k) + 1.0d0
  end do
"""),
}


@pytest.mark.parametrize("source", UNCHECKED.values(), ids=list(UNCHECKED))
def test_nest_whose_check_of_writes_would_read_other_values_stays_on_host(
    tmp_path, source
):
    assert_nest_stays_on_host(
        prepare_source(tmp_path, source, "walls::fill"), tmp_path
    )


def test_forwarded_scalar_of_write_is_checked_as_its_assignment_converts_it(
    tmp_path,
):
    # The check marks the cells that the nest writes.
    prepare_source(tmp_path, HALVED, "walls::fill")
    (entry,) = read_entries(tmp_path)
    assert [
        checked_tuple["indices"]
        for checked_tuple in entry["entry_nests"]["checked_tuples"]
    ] == [["2 * int(points(i) % left * half, kind(k))"]]
