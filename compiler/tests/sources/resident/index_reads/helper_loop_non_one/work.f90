module walls
implicit none
type point
  integer :: xi
end type
type(point), allocatable :: points(:)
integer, allocatable :: nb(:,:)
real(8), allocatable :: v(:)
contains
pure real(8) function interp(f, nbr, idx)
  real(8), intent(in) :: f(:)
  integer, intent(in) :: nbr(:,:), idx
  integer :: j
  interp = 0.0d0
  do j = 1, 2
    interp = interp + f(nbr(j, idx))
  end do
end function
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = 0.5d0 * interp(v, nb, i)
  end do
end subroutine
end module
