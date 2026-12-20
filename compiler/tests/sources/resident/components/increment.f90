subroutine increment(a) bind(c)
  use iso_c_binding, only: c_int
  implicit none
  integer(c_int) :: a(6)
  a(1) = a(1) + 1
end subroutine
