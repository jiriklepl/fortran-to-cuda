program main
use sums
implicit none
integer :: k, i
allocate(a(64), b(64))
do i = 1, 64
  a(i) = 0.1d0 * i
  b(i) = 1
end do
!$fort enter
do k = 1, 4
  call advance()
end do
!$fort leave
print '(2es25.17)', sum(a), sum(b)
!$fort close
end program
