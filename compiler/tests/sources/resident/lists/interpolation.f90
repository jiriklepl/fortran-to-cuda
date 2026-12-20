module interpolation
implicit none
type ipoint
  integer :: xi = 0
  real(8) :: coef = 0
end type
type ibpoint
  integer :: xi = 0
  integer :: interp = 0
  type(ipoint), allocatable :: ip(:)
end type
type(ibpoint), allocatable, target :: points(:)
contains
pure function interpolate(p, u) result(r)
real(8) :: r
type(ibpoint), intent(in) :: p
real(8), intent(in) :: u(:)
integer :: i
r = 0
do i = 1, p%interp
  r = r + p%ip(i)%coef * u(p%ip(i)%xi)
end do
end function
subroutine apply(u)
real(8), contiguous :: u(:)
integer :: i
!$omp parallel do
do i = 1, size(points)
  u(points(i)%xi) = interpolate(points(i), u)
end do
!$omp end parallel do
end subroutine
end module
