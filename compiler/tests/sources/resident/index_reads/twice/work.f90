module walls
implicit none
type point
  integer :: xi, left, flag
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:), w(:)
contains
subroutine fill()
  integer :: i
  do i = 1, size(points)
    points(i)%left = points(i)%left + 3
  end do
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
  end do
end subroutine
end module
