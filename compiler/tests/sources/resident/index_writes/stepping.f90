program stepping
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
allocate(a(4), idx(4), jdx(4))
a = 0
idx = [1, 2, 3, 4]
jdx = 0
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
print '(4i4)', idx
!$fort close
end program
