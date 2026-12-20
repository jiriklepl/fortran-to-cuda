program main
use blocks
implicit none
integer :: i
allocate(a(50), b(50))
do i = 1, 50
  a(i) = cos(0.3d0 * i)
end do
b = 0
!$fort enter
call smooth()
!$fort leave
print '(es25.17)', sum(b)
!$fort close
end program
