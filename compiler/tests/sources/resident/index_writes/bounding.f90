program bounding
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
integer :: i, n
n = 10000
allocate(points(n), v(2 * n + 8), a(1), idx(1), jdx(1))
do i = 1, n
  points(i)%xi = 2 * i
  points(i)%many = 1
  points(i)%flags = 0
end do
v = 0
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, i0)', 'sum of many: ', sum(points%many)
!$fort close
end program
