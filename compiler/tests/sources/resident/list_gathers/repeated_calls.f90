program repeated
use walls
implicit none
integer :: i, j, step
allocate(points(6), u(12), w(6))
u = [(0.5d0 * i, i = 1, 12)]
do i = 1, 6
  points(i)%n = mod(i, 3) + 1
  allocate(points(i)%ip(points(i)%n))
  do j = 1, points(i)%n
    points(i)%ip(j) = stencil_point(1 + mod(i + 2 * j, 12), 0.25d0 * (i + j))
  end do
end do
!$fort enter
do step = 1, 10
  call interpolate()
end do
!$fort leave
print '(6f10.4)', w
!$fort close
end program
