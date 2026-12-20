program flagged
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:), jdx(:)
allocate(a(4), idx(4), jdx(4))
a = 0
jdx = 0
idx = [1, 1, 2, 2]
enabled = .true.
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
enabled = .false.
!$fort enter
call step(a, idx, jdx)
!$fort leave
print '(4f8.3)', a
!$fort close
end program
