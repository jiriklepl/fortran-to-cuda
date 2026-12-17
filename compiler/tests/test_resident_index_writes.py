"""
A nest that writes an array through index values is an entry whose call first
makes the index check, only where the nest leaves what the check reads as it
is: the check runs before the nest.
"""

from typing import NamedTuple

import pytest

from compiler.tests.test_resident_index_reads import (
    prepare_source,
    read_entries,
)

# Each iteration adds to the element that its index value names.
STEP = """module m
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
subroutine step(a, idx, jdx)
  real(8), intent(inout) :: a(:)
  integer, intent(inout){target} :: idx(:), jdx(:)
  integer :: i, j, k
{body}end subroutine
end module
"""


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
    prepared = prepare_source(tmp_path, source, "m::step")
    selection = prepared["selection"]
    (refused,) = [*selection["rejected"], *selection.get("descended", ())]
    assert "possible loop-carried conflict" in refused["reason"]

    # A loop inside the nest may be an entry, which the host calls in each of
    # the nest's iterations, after what the iteration changed.
    assert all(
        "alternative_of" in entry["region"] for entry in read_entries(tmp_path)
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
            entry["region"]["written_resources"],
            [
                requirement["index_resources"]
                for requirement in entry["region"]["injective"]
            ],
        )
        for entry in read_entries(tmp_path)
    ] == [
        (["argument::idx"], []),
        (["argument::a"], [["argument::idx"]]),
    ]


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
}


@pytest.mark.parametrize("kept", KEPT.values(), ids=list(KEPT))
def test_nest_leaving_what_its_check_reads_is_checked(tmp_path, kept):
    prepared = prepare_source(tmp_path, kept.source, "m::step")
    assert prepared["selection"]["entries"] == 1
    (entry,) = read_entries(tmp_path)
    assert [
        requirement["indices"] for requirement in entry["region"]["injective"]
    ] == [kept.indices]


# Each point adds to the cells that its fields name, where the nest only writes
# through index values.
WALLS = """module walls
implicit none
type point
  integer :: xi, left, many
  integer :: flags(2)
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
real(8), parameter :: half = 0.5d0
integer :: sel
real(8) :: reach
contains
pure subroutine halve(k)
  integer, intent(inout) :: k
  k = (k + 1) / 2
end subroutine
subroutine fill()
  integer :: i, j, k
{body}end subroutine
end module
"""


def write_walls(body):
    """Write ``WALLS`` with ``body``."""
    return WALLS.format(body=body)


# The point adds to twice the half of its left, which an integer scalar keeps
# the whole part of.
HALVED = write_walls("""\
  do i = 1, size(points)
    k = points(i)%left * half
    v(2 * k) = v(2 * k) + 1.0d0
  end do
""")


def test_forwarded_scalar_of_write_is_checked_as_its_assignment_converts_it(
    tmp_path,
):
    # The check marks the cells that the nest writes.
    prepare_source(tmp_path, HALVED, "walls::fill")
    (entry,) = read_entries(tmp_path)
    assert [
        requirement["indices"] for requirement in entry["region"]["injective"]
    ] == [["2 * int(points(i) % left * half, kind(k))"]]
