"""
A nest that writes an array through index values and reads it through others
is an entry whose call checks that no read meets the write of another
iteration.
"""

import json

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
        (requirement["indices"], requirement.get("read", False))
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
