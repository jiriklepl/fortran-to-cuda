module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
pure real(8) function near(f, k)
  real(8), intent(in) :: f(:)
  integer, intent(in) :: k
  real(8) :: t(2)
  t = f(k:k + 1)
  near = t(1) + t(2)
end function
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = near(v, points(i)%left)
  end do
end subroutine
end module
