module walls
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
