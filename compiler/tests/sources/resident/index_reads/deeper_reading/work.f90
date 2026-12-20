module walls
implicit none
type point
  integer :: xi
end type
type(point), allocatable :: points(:)
integer, allocatable :: nb(:,:)
real(8), allocatable :: v(:)
contains
subroutine fill()
  integer :: i, j
  real(8) :: s
  do i = 1, size(points)
    s = 0
    do j = 1, 2
      s = s + v(nb(j, i))
    end do
    v(points(i)%xi) = 0.5d0 * s
  end do
end subroutine
end module
