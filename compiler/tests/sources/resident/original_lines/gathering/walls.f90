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
pure real(8) function interp(p) result(s)
  integer, intent(in) :: p
  integer :: j
  s = 0
  do j = 1, points(p)%n
    s = s + points(p)%ip(j)%coef * u(points(p)%ip(j)%xi)
  end do
end function
subroutine local()
  integer :: i, j
  real(8) :: s
  do i = 1, size(points)
    s = 0
    do j = 1, points(i)%n
      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
    end do
    w(i) = s
  end do
end subroutine
end module
