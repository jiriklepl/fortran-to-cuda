"""
The index check tests each **Checked tuple** only in the iterations that reach
it, under the conditions of the IF statements and constructs around it, as the
nest tests them.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.scopes.resident_entries import export_resident_entries
from compiler.tests.test_resident_index_reads import (
    prepare_source,
    read_entries,
)
from compiler.tests.test_resident_index_writes import (
    assert_nest_stays_on_host,
)

# Only the first two iterations add, through index values of which there are
# two: the last two would read past the index array.
FIRST_TWO = dedent("""\
    module m
    implicit none
    contains
    subroutine step(a, idx)
      real(8), intent(inout) :: a(:)
      integer, intent(inout) :: idx(:)
      integer :: i
      do i = 1, 4
        if (i <= 2) a(idx(i)) = a(idx(i)) + 1
      end do
    end subroutine
    end module
    """)


def read_check(prepared):
    """Read the spliced source of the one prepared source."""
    (source,) = prepared["sources"]
    return Path(source["resident"]).read_text()


def test_tuple_is_checked_under_condition_that_reaches_it(tmp_path):
    prepared = prepare_source(tmp_path, FIRST_TWO, "m::step")
    (entry,) = read_entries(tmp_path)
    assert [
        (requirement["loops"], requirement["guards"], requirement["indices"])
        for requirement in entry["region"]["injective"]
    ] == [(["DO i = 1, 4"], [["i <= 2"]], ["idx(i)"])]

    # The bounds test reads idx(i) only where the condition holds.
    check = read_check(prepared)
    assert (
        check.index("DO i = 1, 4")
        < check.index("if (i <= 2) then")
        < check.index("if (any([idx(i)] < lbound(a))")
    )


# Each iteration adds through its index value where the conditions let it.
STEP = dedent("""\
    module m
    implicit none
    type settings
      integer :: limit
    end type
    real(8) :: level
    real :: coarse
    logical :: enabled
    type(settings) :: cfg
    integer, allocatable :: spare(:, :)
    contains
    pure subroutine halve(k)
      integer, intent(inout) :: k
      k = (k + 1) / 2
    end subroutine
    subroutine step(a, idx, jdx)
      real(8), intent(inout) :: a(:)
      integer, intent(inout) :: idx(:), jdx(:)
      integer :: i, j, k
      logical :: reached
    {body}end subroutine
    end module
    """)


def write_step(body):
    """Write ``STEP`` with ``body``."""
    return STEP.format(body=body)


class Reach(NamedTuple):
    """A nest, and what the check of its one tuple tests."""

    source: str
    loops: list[str]
    indices: list[str]

    # As the requirement has them, None where it has none.
    guards: list[list[str]] | None
    ways: list[list[str]] | None


REACHES = {
    "an index value that names no element": Reach(
        write_step("""\
  do i = 1, 4
    if (idx(i) > 0) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        ["DO i = 1, 4"],
        ["idx(i)"],
        [["idx(i) > 0"]],
        None,
    ),
    "a CYCLE before the tuple": Reach(
        write_step("""\
  do i = 1, 4
    if (idx(i) == 0) cycle
    a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        ["DO i = 1, 4"],
        ["idx(i)"],
        [[".NOT. (idx(i) == 0)"]],
        None,
    ),
    "a condition around an inner loop": Reach(
        write_step("""\
  do i = 1, 4
    if (jdx(i) > 0) then
      do j = 1, 2
        if (j <= jdx(i)) a(idx(i) + j) = a(idx(i) + j) + 1
      end do
    end if
  end do
"""),
        ["DO i = 1, 4", "DO j = 1, 2"],
        ["idx(i) + j"],
        [["jdx(i) > 0"], ["j <= jdx(i)"]],
        None,
    ),
    "the branches of an IF construct": Reach(
        write_step("""\
  do i = 1, 4
    if (jdx(i) > 1) then
      a(idx(i)) = 1
    else if (jdx(i) > 0) then
      a(idx(i)) = 2
    end if
  end do
"""),
        ["DO i = 1, 4"],
        ["idx(i)"],
        None,
        [["jdx(i) > 1"], [".not. (jdx(i) > 1)", "jdx(i) > 0"]],
    ),
    "a condition inside another": Reach(
        write_step("""\
  do i = 1, 4
    if (jdx(i) > 0) then
      a(idx(i)) = 1
      if (jdx(i) > 1) a(idx(i)) = 2
    end if
  end do
"""),
        ["DO i = 1, 4"],
        ["idx(i)"],
        [["jdx(i) > 0"]],
        None,
    ),
    "a reference in every iteration": Reach(
        write_step("""\
  do i = 1, 4
    a(idx(i)) = a(idx(i)) + 1
    if (jdx(i) > 0) a(idx(i)) = 0
  end do
"""),
        ["DO i = 1, 4"],
        ["idx(i)"],
        None,
        None,
    ),
    # The nest sets the scalar before the condition, from values it does not
    # change.
    "a forwarded scalar": Reach(
        write_step("""\
  do i = 1, 4
    k = idx(i)
    if (jdx(k) > 0) a(k) = a(k) + 1
  end do
"""),
        ["DO i = 1, 4"],
        ["int(idx(i), kind(k))"],
        [["jdx(int(idx(i), kind(k))) > 0"]],
        None,
    ),
}


@pytest.mark.parametrize("reach", REACHES.values(), ids=list(REACHES))
def test_check_tests_what_nest_tests_on_its_way_to_tuple(tmp_path, reach):
    prepare_source(tmp_path, reach.source, "m::step")
    (entry,) = read_entries(tmp_path)
    assert [
        (
            requirement["loops"],
            requirement["indices"],
            requirement.get("guards"),
            requirement.get("ways"),
        )
        for requirement in entry["region"]["injective"]
    ] == [(reach.loops, reach.indices, reach.guards, reach.ways)]


def test_tuple_reached_on_several_ways_is_checked_once_per_iteration(
    tmp_path,
):
    # Each way sets the flag, and the test follows where one did.
    prepared = prepare_source(
        tmp_path,
        REACHES["the branches of an IF construct"].source,
        "m::step",
    )
    check = read_check(prepared)
    check = check[check.index("fort_seen_1 = .false.") :]
    assert (
        check.index("DO i = 1, 4")
        < check.index("fort_reached = .false.")
        < check.index("if (jdx(i) > 1) then\n")
        < check.index("if (.not. (jdx(i) > 1)) then")
        < check.index("if (jdx(i) > 0) then")
        < check.index("if (fort_reached) then")
        < check.index("if (any([idx(i)] < lbound(a))")
        < check.index("END DO")
    )
    assert check.count("fort_reached = .true.") == 2


# Each point adds to its cell from the cell on its left, in the first two
# iterations of four, of which the last two would read past the points.
FIRST_TWO_READ = dedent("""\
    module m
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:)
    contains
    subroutine fill()
      integer :: i
      do i = 1, 4
        if (i <= 2) v(points(i)%xi) = v(points(i)%left) + 1
      end do
    end subroutine
    end module
    """)


def test_tuple_only_read_is_checked_under_condition_that_reaches_it(
    tmp_path,
):
    prepared = prepare_source(tmp_path, FIRST_TWO_READ, "m::fill")
    (entry,) = read_entries(tmp_path)
    assert [
        (
            requirement["indices"],
            requirement["guards"],
            requirement.get("read_only", False),
        )
        for requirement in entry["region"]["injective"]
    ] == [
        (["points(i) % xi"], [["i <= 2"]], False),
        (["points(i) % left"], [["i <= 2"]], True),
    ]

    # The check of the read reads points(i)%left only where the condition
    # holds.
    check = read_check(prepared)
    read = check[
        check.index(
            "fort_count = fort_starts_1(1)\n",
            check.index("fort_seen_1(points(i) % xi) = fort_count"),
        ) :
    ]
    assert (
        read.index("DO i = 1, 4")
        < read.index("fort_count = fort_count + 1")
        < read.index("if (i <= 2) then")
        < read.index("if (any([points(i) % left] < lbound(v))")
    )


# Nests whose check could not test a condition before the nest runs, or where
# the nest tests it.
UNREACHABLE = {
    "a scalar that the nest computes": write_step("""\
  do i = 1, 4
    k = 0
    if (jdx(i) > 1) k = 1
    if (k > 0) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "a forwarded scalar that a CALL changes": write_step("""\
  do i = 1, 4
    k = jdx(i)
    call halve(k)
    if (k > 1) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "an array that the nest writes": write_step("""\
  do i = 1, 4
    if (jdx(i) > 0) a(idx(i)) = a(idx(i)) + 1
    jdx(i) = 0
  end do
"""),
    "a logical scalar that the nest computes": write_step("""\
  do i = 1, 4
    reached = jdx(i) > 0
    if (reached) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
    "the size of an array along a dimension that the nest varies": write_step("""\
  do i = 1, 4
    if (i <= size(spare, i)) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
}


@pytest.mark.parametrize("source", UNREACHABLE.values(), ids=list(UNREACHABLE))
def test_nest_whose_check_cannot_test_its_conditions_stays_on_host(
    tmp_path, source
):
    assert_nest_stays_on_host(
        prepare_source(tmp_path, source, "m::step"), tmp_path
    )


class Keyed(NamedTuple):
    """A nest under a condition, and what the check keys."""

    source: str
    guards: list[list[str]]

    # What the key holds of what the condition reads.
    values: list[str]


# Conditions on what the nest does not set, other than integer scalars and
# index values.
KEYED = {
    "a logical scalar": Keyed(
        write_step("""\
  do i = 1, 4
    if (.not. enabled) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [[".NOT. enabled"]],
        ["merge(1_c_int64_t, 0_c_int64_t, enabled)"],
    ),
    "a real scalar of 8 bytes": Keyed(
        write_step("""\
  do i = 1, 4
    if (level > 0.5d0) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [["level > 0.5D0"]],
        ["transfer(level, 0_c_int64_t)"],
    ),
    "a default real scalar": Keyed(
        write_step("""\
  do i = 1, 4
    if (coarse > 0.5) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [["coarse > 0.5"]],
        ["transfer(coarse, 0_c_int32_t)"],
    ),
    "an integer component of a scalar structure": Keyed(
        write_step("""\
  do i = 1, 4
    if (i <= cfg%limit) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [["i <= cfg % limit"]],
        ["cfg % limit"],
    ),
    "the size of an array that the nest does not read": Keyed(
        write_step("""\
  do i = 1, 4
    if (i <= size(jdx)) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [["i <= SIZE(jdx)"]],
        ["SIZE(jdx)"],
    ),
    "the upper bound of an array that the nest does not read": Keyed(
        write_step("""\
  do i = 1, 4
    if (idx(i) <= ubound(jdx, 1)) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        [["idx(i) <= UBOUND(jdx, 1)"]],
        ["UBOUND(jdx, 1)"],
    ),
}


@pytest.mark.parametrize("keyed", KEYED.values(), ids=list(KEYED))
def test_check_keys_what_its_conditions_read_by_value(tmp_path, keyed):
    prepare_source(tmp_path, keyed.source, "m::step")
    (entry,) = read_entries(tmp_path)
    assert [
        (requirement["guards"], requirement["values"])
        for requirement in entry["region"]["injective"]
    ] == [(keyed.guards, keyed.values)]


def test_check_asks_whether_array_whose_size_it_keys_is_there(tmp_path):
    prepared = prepare_source(
        tmp_path,
        write_step("""\
  do i = 1, 4
    if (i <= size(spare)) a(idx(i)) = a(idx(i)) + 1
  end do
"""),
        "m::step",
    )
    (entry,) = read_entries(tmp_path)
    assert [
        (requirement["values"], requirement["there"])
        for requirement in entry["region"]["injective"]
    ] == [(["SIZE(spare)"], ["allocated(spare)"])]

    # The key asks for the size only where the array is allocated.
    check = read_check(prepared)
    assert check.index("fort_resident = allocated(spare)") < check.index(
        "int(SIZE(spare), c_int64_t)"
    )


# Each point writes its cell, and reads the cell on its left where a condition
# lets it.
READ_UNDER = dedent("""\
    module m
    implicit none
    type point
      integer :: xi, left
    end type
    type(point), allocatable :: points(:)
    real(8), allocatable :: v(:), w(:)
    contains
    subroutine fill()
      integer :: i, k
      do i = 1, size(points)
    {body}    v(points(i)%xi) = 0
        if ({condition}) v(points(i)%xi) = v(points(i)%left) + 1
      end do
    end subroutine
    end module
    """)

# Conditions of the read that the check could not test before the nest, with
# what the nest sets before them.
UNREACHABLE_READS = {
    "a scalar that the nest computes": READ_UNDER.format(
        body="""\
    k = 0
    if (points(i)%left > 0) k = 1
""",
        condition="k > 0",
    ),
    "an array that the nest writes": READ_UNDER.format(
        body="""\
    w(i) = 1
""",
        condition="w(i) > 0",
    ),
}


@pytest.mark.parametrize(
    "source", UNREACHABLE_READS.values(), ids=list(UNREACHABLE_READS)
)
def test_nest_reading_under_condition_check_cannot_test_stays_on_host(
    tmp_path, source
):
    assert_nest_stays_on_host(
        prepare_source(tmp_path, source, "m::fill"), tmp_path
    )


# Nests whose check could test the conditions of a tuple only in iterations
# that the nest does not test them in.
UNPLACED = {
    "a condition in a loop that the first reference is not in": write_step(
        """\
  do i = 1, 4
    if (i > 1) a(idx(i)) = a(idx(i)) + 1
    do j = 1, 2
      if (jdx(j) > 0) a(idx(i)) = 0
    end do
  end do
"""
    ),
    "ways that part before a loop whose bound reads index values": write_step(
        """\
  do i = 1, 4
    if (jdx(i) > 1) then
      do j = 1, jdx(i)
        a(idx(i) + j) = 1
      end do
    else
      do j = 1, jdx(i)
        a(idx(i) + j) = 2
      end do
    end if
  end do
"""
    ),
}


def export_step(tmp_path, source):
    """
    Export the entry of the nest of ``m::step`` in ``source``, before its proof:
    not those of the loops inside it.
    """
    path = tmp_path / "work.f90"
    path.write_text(source)
    exported = export_resident_entries(
        [path], ["m::step"], tmp_path / "exported"
    )
    (entry,) = (
        item for item in exported["entries"] if "alternative_of" not in item
    )
    return entry


@pytest.mark.parametrize("source", UNPLACED.values(), ids=list(UNPLACED))
def test_tuple_whose_conditions_check_cannot_place_gets_no_requirement(
    tmp_path, source
):
    assert export_step(tmp_path, source)["injective"] == []


def test_ways_that_part_before_loop_whose_bound_reads_no_index_values_are_checked(
    tmp_path,
):
    # The check runs the inner loop under no condition, and tests the ways in
    # it.
    source = UNPLACED[
        "ways that part before a loop whose bound reads index values"
    ].replace("do j = 1, jdx(i)", "do j = 1, 2")
    assert [
        (requirement["loops"], requirement.get("guards"), requirement["ways"])
        for requirement in export_step(tmp_path, source)["injective"]
    ] == [
        (
            ["DO i = 1, 4", "DO j = 1, 2"],
            None,
            [["jdx(i) > 1"], [".not. (jdx(i) > 1)"]],
        )
    ]
