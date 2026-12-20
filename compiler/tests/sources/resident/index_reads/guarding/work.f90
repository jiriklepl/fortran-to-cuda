module walls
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
