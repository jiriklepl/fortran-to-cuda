program counting
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(2 * n + 8))
do i = 1, n
  points(i)%xi = 2 * i
  points(i)%left = 0
  points(i)%many = 0
  points(i)%flags = 0
end do
v = 0
!$fort enter
counts = 1
call fill()
counts(1) = 3
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, f8.1)', 'v(5): ', v(5)
!$fort close
end program
