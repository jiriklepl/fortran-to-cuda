program skipping
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
allocate(a(4), idx(4), jdx(4))
a = 0
jdx = 0
idx = [1, 0, 2, 0]
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
idx = [1, 0, 1, 0]
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
!$fort close
end program
