program keeping
use kept
implicit none
real(8), allocatable :: pr(:,:,:)
integer :: i, j, k, step
allocate(pr(nx, ny, nz))
do k = 1, nz
do j = 1, ny
do i = 1, nx
pr(i,j,k) = 0.5d0 * mod(i + 2*j + 3*k, 7)
end do
end do
end do
!$fort enter
do step = 1, 3
call grow(pr, 1.5d0)
call fix(pr, .false.)
end do
call fix(pr, .true.)
call grow(pr, 0.5d0)
call fix(pr, .false.)
!$fort leave
print '(f0.6,1x,f0.6,1x,f0.6)', ref%value, sum(pr), pr(3,2,1)
!$fort close
end program
