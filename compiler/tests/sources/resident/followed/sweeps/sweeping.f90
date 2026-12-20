program sweeping
use sweeps
implicit none
real(8), allocatable :: a(:)
integer :: i, n
allocate(a(64))
do i = 1, size(a)
a(i) = sin(0.3d0 * i)
end do
!$fort enter
do n = 1, 3
call step(a)
end do
!$fort leave
print '(es24.16)', sum(a), a(1), a(2), a(size(a))
!$fort close
end program
