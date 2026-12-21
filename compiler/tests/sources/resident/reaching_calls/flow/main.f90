program main
use flow
implicit none
integer :: k
allocate(u(64), w(64))
u = 1
w = 0.5d0
!$fort enter
do k = 1, 3
  call stage(k)
end do
!$fort leave
print '(3es25.17)', sum(u), sum(w), sum(beta)
!$fort close
end program
