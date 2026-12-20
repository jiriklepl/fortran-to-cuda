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
  real(8) :: t(2)
  do i = 1, size(points)
    t = v(points(i)%left:points(i)%left + 1)
    v(points(i)%xi) = t(1) + t(2)
  end do
end subroutine
end module
