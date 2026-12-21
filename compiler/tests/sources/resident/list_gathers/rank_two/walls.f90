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
type(point), allocatable :: points(:, :)
real(8), allocatable :: u(:), w(:, :)
contains
subroutine interpolate()
  integer :: i, j, k
  real(8) :: s
  do k = lbound(points, 2), ubound(points, 2)
    do i = lbound(points, 1), ubound(points, 1)
      s = 0
      do j = 1, points(i, k)%n
        s = s + points(i, k)%ip(j)%coef * u(points(i, k)%ip(j)%xi)
      end do
      w(i, k) = s
    end do
  end do
end subroutine
end module
