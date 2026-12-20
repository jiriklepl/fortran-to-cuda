program halving
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(2 * n + 8))
do i = 1, n
  points(i) = point(2 * i + 2, 2 * i + 1)
end do
v = [(dble(i), i = 1, 2 * n + 8)]
!$fort enter
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
!$fort close
end program
