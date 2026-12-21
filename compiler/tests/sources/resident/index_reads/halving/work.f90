module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
real(8), parameter :: half = 0.5d0
contains
subroutine fill()
  integer :: i, k
  do i = 1, size(points)
    k = points(i)%left * half
    v(points(i)%xi) = v(2 * k) + 1.0d0
  end do
end subroutine
end module
