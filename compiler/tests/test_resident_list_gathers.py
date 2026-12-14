"""
A nest that reads the lists of the elements of an array where it chooses the
element reads gathered copies of them.
"""

import pytest

from compiler.resident.list_gathers import gather_lists

# Each point interpolates from the points of its own list.
WALLS = """module walls
implicit none
type stencil_point
  integer :: xi
  real(8) :: coef
end type
type point
  integer :: n
  type(stencil_point), allocatable :: ip(:)
end type
type(point), allocatable :: points(:)
real(8), allocatable :: u(:), w(:)
contains
subroutine interpolate()
  integer :: i, j
  real(8) :: s
  do i = 1, size(points)
    s = 0
    do j = 1, points(i)%n
      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
    end do
    w(i) = s
  end do
end subroutine
end module
"""


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # The nest changes an element: the copies would not see it.
        (
            "    w(i) = s\n",
            "    w(i) = s\n    points(i)%n = 0\n",
            "the nest assigns the array of the lists: points",
        ),
        # A routine may change the lists.
        (
            "    w(i) = s\n",
            "    w(i) = s\n    call touch(i)\n",
            "the nest may change what the lists hold: CALL touch(i)",
        ),
        # The list is named for its size.
        (
            "do j = 1, points(i)%n",
            "do j = 1, size(points(i)%ip)",
            "the nest names a list in another way",
        ),
        # The read goes on over two lines.
        (
            "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
            "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j) &\n"
            "                                       %xi)\n",
            "a read of a list does not stand on one line",
        ),
    ],
)
def test_a_nest_that_may_do_more_than_read_its_lists_reads_them_as_they_are(
    old, new, reason
):
    assert WALLS.count(old) == 1
    text = WALLS.replace(old, new).replace(
        "end module",
        "subroutine touch(i)\n  integer :: i\nend subroutine\nend module",
    )
    changed, records = gather_lists(text, ["walls::interpolate"])
    assert changed == text
    (record,) = records
    assert record["reason"].startswith(reason)


def test_a_list_whose_element_the_nest_does_not_choose_is_left_alone():
    # The element is the same in every iteration: it is bound as it is.
    fixed = WALLS.replace(
        "subroutine interpolate()\n  integer :: i, j\n",
        "subroutine interpolate(m)\n  integer, intent(in) :: m\n"
        "  integer :: i, j\n",
    ).replace("points(i)%ip(j)", "points(m)%ip(j)")
    assert gather_lists(fixed, ["walls::interpolate"]) == (fixed, [])
