module walls
implicit none
type stencil_point
  integer :: xi
  real(8) :: coef
end type
type point
  type(stencil_point), allocatable :: ip(:)
end type
type(point), allocatable :: points(:)
real(8), allocatable :: u(:), w(:)
integer :: count_n, n_points
contains
subroutine interpolate()
  integer :: i, j
  real(8) :: s
  do i = 1, n_points
    s = 0
    do j = 1, count_n
      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
    end do
    w(i) = s
  end do
end subroutine
subroutine mutate_points()
  points(3)%ip(1)%coef = 5.0d0
end subroutine
subroutine run_stay()
  !$fort enter
  call interpolate()
  !$fort observe(w)
  print '(4f10.4)', w
  points(2)%ip(1)%coef = 4.0d0
  call interpolate()
  !$fort observe(w)
  print '(4f10.4)', w
  deallocate(points(1)%ip)
  allocate(points(1)%ip(2))
  points(1)%ip = [stencil_point(3, 1.5d0), stencil_point(4, 2.5d0)]
  call interpolate()
  !$fort observe(w)
  print '(4f10.4)', w
  call mutate_points()
  call interpolate()
  !$fort leave
  print '(4f10.4)', w
  !$fort close
end subroutine
end module
