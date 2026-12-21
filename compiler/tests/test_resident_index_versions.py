"""Preparing both ways of changing a read Index array between calls."""

from textwrap import dedent

from compiler.tests.resident_application_support import ProgramGroup

# Module arrays: each call of ``step`` sets the elements that ``idx`` names
# from those that ``jdx`` names, and ``change`` points every read at the
# first element, which the first iteration writes.
READING = dedent("""\
    module m
    implicit none
    real(8), allocatable :: a(:)
    integer, allocatable :: idx(:), jdx(:)
    contains
    subroutine step()
      integer :: i
      do i = 1, 4
        a(idx(i)) = a(jdx(i)) + 1
      end do
    end subroutine
    subroutine change()
      integer :: i
      do i = 1, size(jdx)
        jdx(i) = 1
      end do
    end subroutine
    end module
    """)

READ_CALLING = """program reading
use m
implicit none
allocate(a(4), idx(4), jdx(4))
a = 0
idx = [1, 2, 3, 4]
jdx = [1, 2, 3, 4]
!$fort enter
call step()
{between}
call step()
!$fort leave
print '(4f8.1)', a
!$fort close
end program
"""


# What changes ``jdx`` between the calls.
READ_BETWEEN = {
    "by_entry": "call change()",
    "by_host": "jdx = 1",
}


READ_PROGRAMS = ProgramGroup(
    READING,
    ("m::step", "m::change"),
    {
        name: READ_CALLING.format(between=change)
        for name, change in READ_BETWEEN.items()
    },
    original_name="reading",
)


def test_grouping_read_index_changes_preserves_preparation(tmp_path):
    READ_PROGRAMS.check_preparation(tmp_path)
