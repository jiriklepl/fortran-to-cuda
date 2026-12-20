module stencils
use walls, only: points, u
implicit none
contains
pure real(8) function interp(p) result(s)
  integer, intent(in) :: p
  integer :: j
  s = 0
  do j = 1, points(p)%n
    s = s + points(p)%ip(j)%coef * u(points(p)%ip(j)%xi)
  end do
end function
end module
