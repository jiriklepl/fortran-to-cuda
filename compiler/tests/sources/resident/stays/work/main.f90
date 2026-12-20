program main
use work
implicit none
real(8), allocatable :: x(:)
integer :: k
allocate(x(100))
x = 1
do k = 1, 3
  call step(x, 100)
  ! Host code of the caller, in the stay: the device has the newest values of x.
  x(1:50) = x(1:50) + 1
end do
!$fort leave
print '(es25.17)', sum(x)
!$fort close
end program
