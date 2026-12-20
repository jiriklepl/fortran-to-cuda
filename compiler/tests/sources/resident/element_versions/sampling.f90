program sampling
use shapes, only: point, points
use user, only: sample, u, w
implicit none
integer :: i
allocate(points(7), u(3, 4, 2), w(7))
do i = 1, 7
  points(i) = point(1 + mod(2 * i, 3), 1 + mod(i, 4), 1 + mod(i, 2), 0.25d0 * i)
end do
u = reshape([(1d0 * i, i = 1, 24)], [3, 4, 2])
w = 0
!$fort enter
call sample()
!$fort leave
print '(7f10.4)', w
!$fort close
end program
