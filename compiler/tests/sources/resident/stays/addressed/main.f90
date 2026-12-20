program main
use addressed
implicit none
integer :: step, i
allocate(u(16), last%buffer(16))
do i = 1, 16
  u(i) = sin(0.5d0 * i)
end do
!$fort enter
do step = 1, 3
  call advance()
end do
!$fort leave
print '(es25.17)', sum(u)
!$fort close
end program
