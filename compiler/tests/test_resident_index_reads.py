"""
A nest that writes an array through index values and reads it through others
is an entry whose call checks that no read meets the write of another
iteration.
"""

import json
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_fortran

# Each point writes its cell from the cells of its neighbours.
FILL = """module walls
implicit none
type point
  integer :: xi, left, right
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 0.5d0 * (v(points(i)%left) + v(points(i)%right))
  end do
end subroutine
end module
"""


def test_a_nest_that_reads_beside_its_index_writes_checks_the_reads_too(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text(FILL)
    prepared = prepare(
        ResidentProject((source,), Selection(("walls::fill",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["nests"],
    ) == (
        1,
        1,
    )

    # The tuples that the nest only reads are requirements marked so.
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    (entry,) = package[0]["entries"]
    assert [
        (requirement["indices"], requirement.get("read_only", False))
        for requirement in entry["region"]["injective"]
    ] == [
        (["points(i) % xi"], False),
        (["points(i) % left"], True),
        (["points(i) % right"], True),
    ]

    # The check numbers the iterations: a read may name only the element of a
    # write of its own iteration.
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    assert (
        "else if (fort_seen_1(points(i) % left) /= 0 .and. "
        "fort_seen_1(points(i) % left) /= fort_count) then"
    ) in text
    assert "fort_seen_1(points(i) % xi) = fort_count" in text


def test_a_tuple_read_in_a_helper_stays_unchecked(tmp_path):
    # The check covers the nest's own statements: a read in a helper keeps the
    # nest on the host.
    helped = FILL.replace(
        "    v(points(i)%xi) = 0.5d0 * (v(points(i)%left) + v(points(i)%right))",
        "    v(points(i)%xi) = 0.5d0 * (near(v, points(i)%left) + v(points(i)%right))",
    ).replace(
        "end subroutine\nend module",
        "end subroutine\n"
        "pure real(8) function near(f, k)\n"
        "  real(8), intent(in) :: f(:)\n"
        "  integer, intent(in) :: k\n"
        "  near = f(k)\n"
        "end function\n"
        "end module",
    )
    source = tmp_path / "walls.f90"
    source.write_text(helped)
    prepared = prepare(
        ResidentProject((source,), Selection(("walls::fill",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert prepared["selection"]["entries"] == 0


# One nest writes the array through index values; the other only reads it,
# through others.
WRITE_PASS = """\
  do i = 1, size(cell)
    a(cell(i)) = v(i)
  end do
"""
READ_PASS = """\
  do i = 1, size(cell)
    b(i) = a(cell(i) + 1)
  end do
"""
PASSES = """module passes
implicit none
integer, allocatable :: cell(:)
real(8), allocatable :: a(:), b(:), v(:)
contains
subroutine twopass()
  integer :: i
{nests}end subroutine
end module
"""


def prepare_source(tmp_path, source, procedure):
    path = tmp_path / "work.f90"
    path.write_text(source)
    return prepare(
        ResidentProject((path,), Selection((procedure,))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )


def read_reports(prepared):
    return [
        json.loads((Path(entry) / "compiler-report.json").read_text())
        for entry in prepared["entries"]
    ]


@pytest.mark.parametrize(
    "nests",
    [WRITE_PASS + READ_PASS, READ_PASS + WRITE_PASS],
    ids=["read after", "read before"],
)
def test_a_nest_that_only_reads_the_array_is_not_joined_to_one_that_writes_it(
    tmp_path, nests
):
    prepared = prepare_source(
        tmp_path, PASSES.format(nests=nests), "passes::twopass"
    )
    assert prepared["selection"]["entries"] == 1

    # A nest that does not write the array has no requirement: the check covers
    # only the tuple that writes.
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    (entry,) = package[0]["entries"]
    assert [
        requirement["indices"] for requirement in entry["region"]["injective"]
    ] == [["cell(i)"]]

    # Joined, the read would meet the writes of other iterations, which nothing
    # checked: the nests stay two regions.
    (report,) = read_reports(prepared)
    assert len(report["scoped"]["region_execution"]) == 2


# The first nest reads beside its writes; the second only reads, through other
# index values.
FILL_AND_READ = """module walls
implicit none
type point
  integer :: xi, left, right
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left)
  end do
  do i = 1, size(points)
    w(i) = v(points(i)%right)
  end do
end subroutine
end module
"""


def test_nests_whose_reads_are_not_all_checked_are_entries_of_their_own(
    tmp_path,
):
    # A check of the first nest's reads would leave out the second's: each nest
    # is an entry, and only the first one's reads are checked.
    prepared = prepare_source(tmp_path, FILL_AND_READ, "walls::fill")
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    assert [
        (
            len(entry["region"]["source_loop_spans"]),
            [
                (requirement["indices"], requirement.get("read_only", False))
                for requirement in entry["region"]["injective"]
            ],
        )
        for entry in package[0]["entries"]
    ] == [
        (1, [(["points(i) % xi"], False), (["points(i) % left"], True)]),
        (1, []),
    ]
    assert all(
        len(report["scoped"]["region_execution"]) == 1
        for report in read_reports(prepared)
    )


# Each point writes its cell, and a helper writes another cell by Copy-back.
PUT = """module walls
implicit none
type point
  integer :: xi, yi
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
pure subroutine put(x, value)
  real(8), intent(out) :: x
  real(8), intent(in) :: value
  x = value
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 1.0d0
    call put(v(points(i)%yi), dble(i))
  end do
end subroutine
end module
"""


# The same, in a nest of its own.
PUT_AFTER = PUT.replace(
    "    v(points(i)%xi) = 1.0d0\n",
    """\
    v(points(i)%xi) = 1.0d0
  end do
  do i = 1, size(points)
""",
)


@pytest.mark.parametrize(
    ("source", "checked"),
    [(PUT, []), (PUT_AFTER, [[["points(i) % xi"]]])],
    ids=["beside the write", "in a nest of its own"],
)
def test_an_element_passed_to_a_helper_is_no_read(tmp_path, source, checked):
    # No check would find two points that pass one cell: the nest that passes
    # it stays on the host.
    prepared = prepare_source(tmp_path, source, "walls::fill")
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    assert [
        [requirement["indices"] for requirement in entry["region"]["injective"]]
        for entry in package[0]["entries"]
    ] == checked
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# Each point writes its cell, and a helper that takes the whole array writes
# another cell.
SCATTER = """module walls
implicit none
type point
  integer :: xi, yi
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
pure subroutine scatter(f, k, value)
  real(8), intent(inout) :: f(:)
  integer, intent(in) :: k
  real(8), intent(in) :: value
  f(k) = value
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 1.0d0
    call scatter(v, points(i)%yi, dble(i))
  end do
end subroutine
end module
"""


def test_a_tuple_that_only_a_helper_writes_through_stays_unchecked(tmp_path):
    # The check covers the tuples of the nest's own statements: the nest stays
    # on the host.
    prepared = prepare_source(tmp_path, SCATTER, "walls::fill")
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "WAW possible loop-carried conflict" in rejected["reason"]


# A point without a neighbour on the left, which has 0 there, reads no cell.
GUARDED = """module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    if (points(i)%left > 0) then
      v(points(i)%xi) = v(points(i)%left)
    else
      v(points(i)%xi) = 0
    end if
  end do
end subroutine
end module
"""


def test_a_read_is_checked_in_the_iterations_that_reach_it(tmp_path):
    # A point that reads no cell may name none.
    prepare_source(tmp_path, GUARDED, "walls::fill")
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    (entry,) = package[0]["entries"]
    (read,) = [
        requirement
        for requirement in entry["region"]["injective"]
        if requirement.get("read_only")
    ]
    assert read["where"] == "((points(i) % left > 0))"
