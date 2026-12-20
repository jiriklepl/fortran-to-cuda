program interpolating
use tables, only: other => points
use walls
implicit none
integer :: i, j
allocate(u(6), w(3), points(3))
allocate(other(3))
u = [(1d0 * i, i = 1, 6)]
do i = 1, 3
  points(i)%n = i + 1
  allocate(points(i)%ip(i + 1))
  do j = 1, i + 1
    points(i)%ip(j)%xi = j + i - 1
    points(i)%ip(j)%coef = 0.25d0 * j
  end do
  allocate(other(i)%ip(1))
  other(i)%n = 1
  other(i)%ip(1) = stencil_point(5, 100d0)
end do
call interpolate()
print '(3f10.4)', w
end program
