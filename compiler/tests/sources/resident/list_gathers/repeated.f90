program repeated
use walls
implicit none
integer :: step
allocate(points(1), u(1), w(1))
u = 2
points(1)%n = 1
allocate(points(1)%ip(2))
points(1)%ip = stencil_point(1, 0.25d0)
!$fort enter
call interpolate()
points(1)%n = 2
do step = 1, 5
  call interpolate()
end do
!$fort leave
print '(f10.4)', w
!$fort close
end program
