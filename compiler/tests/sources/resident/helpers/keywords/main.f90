program keywords
use k
implicit none
real(8), allocatable :: a(:)
integer :: i
allocate(a(100))
a = [(0.1d0 * i, i = 1, 100)]
!$fort enter
call entry(a, 100)
!$fort leave
print '(2es25.17)', sum(a), a(100)
!$fort close
end program
