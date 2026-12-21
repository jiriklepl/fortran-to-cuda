program first_two
use m
implicit none
real(8), allocatable :: a(:)
integer, allocatable :: idx(:)
allocate(a(4), idx(2))
a = 0
idx = [1, 2]
!$fort enter
call step(a, idx)
!$fort leave
print '(4f8.3)', a
!$fort close
end program
