program main
use molds
implicit none
integer :: i
allocate(a(32))
do i = 1, 32
  a(i) = sin(0.2d0 * i)
end do
!$fort enter
call step()
!$fort leave
print '(2es25.17)', sum(b), sum(c)
!$fort close
end program
