module outer
use stencils, only: interp
implicit none
contains
pure real(8) function twice(p) result(s)
  integer, intent(in) :: p
  s = 2 * interp(p)
end function
end module
