program writer
use walls
implicit none
integer :: i, j
allocate(points(4), u(8), w(4))
u = [(0.5d0 * i, i = 1, 8)]
do i = 1, 4
  points(i)%n = 2
  allocate(points(i)%ip(2))
  do j = 1, 2
    points(i)%ip(j) = stencil_point(1 + mod(i + j, 8), 0.25d0 * (i + j))
  end do
end do
!$fort enter
call interpolate()
call update_coefs()
call interpolate()
!$fort leave
print '(4f10.4)', w
!$fort close
end program
