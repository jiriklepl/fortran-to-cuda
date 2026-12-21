program profiled
use profiling
implicit none
real(8), allocatable :: u(:,:,:), w(:,:,:)
integer :: i, j, k, step_number
nx = 16
ny = 12
nz = 10
allocate(u(nx,ny,nz), w(nx,ny,nz), current%energy(nz), current%flux(nz), mean%energy(nz), runs(2))
allocate(runs(1)%profs%flux(nz), runs(1)%profs%energy(nz))
current%energy = 0
current%flux = 0
mean%energy = 0
runs(1)%profs%flux = 0
runs(1)%profs%energy = 0
do k = 1, nz
do j = 1, ny
do i = 1, nx
u(i,j,k) = 0.125d0 * mod(i + 2 * j + 3 * k, 5)
w(i,j,k) = 0.25d0 * mod(i * j + k, 3)
end do
end do
end do
!$fort enter
do step_number = 1, 4
call step(u, w, 0.125d0)
end do
!$fort leave
print '(a,*(1x,f0.9))', 'energy', current%energy
print '(a,*(1x,f0.9))', 'flux', current%flux
print '(a,*(1x,f0.9))', 'mean', mean%energy
print '(a,2(1x,f0.9))', 'more', largest, runs(1)%profs%flux(1)
!$fort close
end program
