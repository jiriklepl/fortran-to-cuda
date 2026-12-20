module shapes
use data
implicit none
contains
pure function weighted(p, f) result(r)
  type(point), intent(in) :: p
  real(8), intent(in) :: f(:)
  real(8) :: r
  r = p%dist * f(p%xi)
end function
end module
