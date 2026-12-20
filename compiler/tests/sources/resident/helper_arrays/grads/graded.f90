program graded
use grads
implicit none
integer, parameter :: n = 8
real(8) :: u(n+2,n+2), w(n+2,n+2), total(n)
integer :: i, j
do j = 1, n+2
do i = 1, n+2
u(i,j) = 0.25d0 * mod(i + 2*j, 5)
w(i,j) = 0.125d0 * mod(3*i + j, 7)
end do
end do
total = 0
!$fort enter
call sums(u, w, total, n)
!$fort leave
print '(8(1x,f0.6))', total
!$fort close
end program
