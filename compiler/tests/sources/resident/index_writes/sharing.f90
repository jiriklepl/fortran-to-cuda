program sharing
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(n))
do i = 1, n
  points(i)%xi = i
  points(i)%left = 0
  points(i)%many = 0
  points(i)%flags = 0
end do
v = 0
!$fort enter
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, f8.1)', 'v(1): ', v(1)
!$fort close
end program
