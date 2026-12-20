program twice
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(10 * n + 200), w(n))
do i = 1, n
  points(i) = point(10 * i + 100, 10 * i + 84, 0)
end do
v = [(dble(i), i = 1, 10 * n + 200)]
w = 0
!$fort enter
call fill()
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
!$fort close
end program
