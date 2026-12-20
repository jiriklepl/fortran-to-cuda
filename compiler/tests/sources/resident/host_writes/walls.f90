module walls
implicit none
type point
  integer :: xi, left
end type
type box
  integer :: held = 0
end type
type(point), allocatable :: points(:)
integer, allocatable :: xis(:)
real(8), allocatable :: va(:), w(:)
interface assignment(=)
  module procedure take
end interface
contains
subroutine read_f()
  integer :: i
  do i = 1, size(points)
    w(i) = dble(points(i)%left)
  end do
end subroutine
subroutine add_a()
  integer :: i
  do i = 1, size(xis)
    va(xis(i)) = va(xis(i)) + 1.0d0
  end do
end subroutine
subroutine set_field()
  points(5)%left = 8
end subroutine
integer function bump_field()
  points(5)%left = 8
  bump_field = 1
end function
subroutine set_dummy(a)
  integer, intent(inout) :: a(:)
  a(5) = 8
end subroutine
subroutine set_xis()
  xis(5) = xis(4)
end subroutine
subroutine take(to, from)
  type(box), intent(out) :: to
  integer, intent(in) :: from
  to%held = from
  xis(5) = xis(4)
end subroutine
end module
