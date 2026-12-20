program interpolating
use walls
implicit none
integer :: i, j, first
allocate(points(6), u(12), w(6))
u = [(0.5d0 * i, i = 1, 12)]
do i = 1, 6
  first = merge(0, 1, i == 4)
  points(i)%n = mod(i, 3) + 1
  allocate(points(i)%ip(first:points(i)%n))
  do j = first, points(i)%n
    points(i)%ip(j) = stencil_point(1 + mod(i + 2 * j, 12), 0.25d0 * (i + j))
  end do
end do
!$fort enter
call interpolate()
!$fort leave
print '(6f10.4)', w
deallocate(points(5)%ip)
allocate(points(5)%ip(4))
points(5)%n = 4
points(5)%ip = [(stencil_point(j + 6, 0.125d0 * j), j = 1, 4)]
!$fort enter
call interpolate()
!$fort observe(w)
print '(6f10.4)', w
points(2)%ip(1)%coef = 4
points(3)%ip(1)%xi = 12
call interpolate()
!$fort leave
print '(6f10.4)', w
!$fort close
end program
