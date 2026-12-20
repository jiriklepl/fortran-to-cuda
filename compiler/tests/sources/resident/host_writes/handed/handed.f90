module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine shift(pts)
  type(point), intent(inout) :: pts(:)
  integer :: i
  do i = 1, size(pts)
    pts(i)%left = pts(i)%left + 3
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
  end do
end subroutine
end module
