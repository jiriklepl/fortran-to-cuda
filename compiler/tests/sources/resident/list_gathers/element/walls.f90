module walls
implicit none
type stencil_point
  integer :: xi
  real(8) :: coef
end type
type point
  integer :: n
  type(stencil_point), allocatable :: ip(:)
end type
type(point), allocatable :: points(:)
real(8), allocatable :: u(:), w(:)
contains
pure real(8) function interp_point(p, f) result(s)
  type(point), intent(in) :: p
  real(8), intent(in) :: f(:)
  integer :: j
  s = 0
  do j = 1, p%n
    s = s + p%ip(j)%coef * f(p%ip(j)%xi)
  end do
end function
end module
