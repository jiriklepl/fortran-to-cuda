program fields
use components
implicit none
real(8), allocatable :: c(:,:,:)
integer :: i, j, m, n
allocate(c(32, 8, 3))
do m = 1, 3
do j = 1, 8
do i = 1, 32
c(i,j,m) = sin(0.3d0 * i + j) + m
end do
end do
end do
!$fort enter
do n = 1, 2
call step(c)
end do
!$fort leave
print '(es24.16)', sum(c), c(5,5,1), c(5,5,2), c(5,5,3)
!$fort close
end program
