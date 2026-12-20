program selecting
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(n / 2 + 2))
do i = 1, n
  points(i)%xi = (i + 1) / 2 + 2
  points(i)%left = 0
  points(i)%many = 0
  points(i)%flags = [merge(1, 0, mod(i, 2) == 0), 1]
end do
v = 0
!$fort enter
sel = 1
call fill()
sel = 2
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, f8.1)', 'v(3): ', v(3)
!$fort close
end program
