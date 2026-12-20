program main
use data
use user
implicit none
integer :: n
allocate(points(50), u(50), w(50))
do n = 1, 50
  points(n) = point(51 - n, 0.5d0 * n)
  u(n) = n
end do
!$fort enter
do n = 1, 3
  call scale()
  call sample()
end do
!$fort leave
print '(es25.17)', sum(w)
!$fort close
end program
