module walls
use iso_c_binding, only: c_double, c_int
implicit none
type, bind(c) :: point
  integer(c_int) :: xi, yj, zk
  real(c_double) :: dist
end type
type(point), allocatable :: points(:)
real(8), allocatable :: u(:,:,:), w(:)
contains
function weighted(p, f) result(r) bind(c, name='weighted_c')
  type(point), intent(in) :: p
  real(c_double), intent(in) :: f
  real(c_double) :: r
  r = p%dist * f
end function

subroutine sample()
  integer :: i
  do i = 1, size(points)
    w(i) = weighted(points(i), u(1, 1, 1))
  end do
end subroutine
end module
