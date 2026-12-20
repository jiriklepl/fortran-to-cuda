program halving
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(2 * n))
do i = 1, n
  points(i)%xi = 0
  points(i)%left = 2 * i + 1
  points(i)%many = 0
  points(i)%flags = 0
end do
v = 0
!$fort enter
call fill()
!$fort leave
points%left = [(i + 1, i = 1, n)]
!$fort enter
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, f8.1)', 'v(2): ', v(2)
!$fort close
end program
