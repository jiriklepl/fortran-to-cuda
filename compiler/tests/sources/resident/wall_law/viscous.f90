module viscous
implicit none
integer, parameter :: knd = 8
type point
  integer :: component, i, j
  real(knd) :: distance
end type
type(point), allocatable :: points(:)
contains
subroutine stress(u2, v2, u, v, nu)
real(knd), dimension(-2:,-2:), intent(inout) :: u2, v2
real(knd), dimension(-2:,-2:), intent(in) :: u, v, nu
integer :: m, e(2)
real(knd) :: vel(2), force
!$omp parallel do private(m, e, vel, force)
do m = 1, size(points)
  e = 0
  e(points(m)%component) = 1
  vel = [u(points(m)%i, points(m)%j), v(points(m)%i, points(m)%j)]
  force = - (nu(points(m)%i, points(m)%j) + nu(points(m)%i + e(1), points(m)%j + e(2))) / 2 &
          * vel(points(m)%component) / points(m)%distance
  select case (points(m)%component)
    case (1)
      u2(points(m)%i, points(m)%j) = u2(points(m)%i, points(m)%j) + force
    case default
      v2(points(m)%i, points(m)%j) = v2(points(m)%i, points(m)%j) + force
  end select
end do
!$omp end parallel do
end subroutine
end module
