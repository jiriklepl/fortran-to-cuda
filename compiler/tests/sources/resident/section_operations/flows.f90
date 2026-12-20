module flows
implicit none
integer, parameter :: knd = kind(1d0)
real(knd), allocatable :: rhs(:,:,:), dx(:), dy(:), dz(:), u(:,:,:)
integer, allocatable :: kinds(:,:,:)
contains
subroutine rate(a, r, nx, ny, nz)
real(knd), intent(in) :: a(:,:)
real(knd), intent(out) :: r
integer, intent(in) :: nx, ny, nz
real(knd) :: w(3), mean
integer :: j, k, n
r = 0
do k = 1, size(a, 2)
  r = r + sum(a(:,k)) * dz(k)
end do
mean = 0
do k = 1, nz
  mean = mean + sum(rhs(1:nx,1:ny,k) * spread(dx(1:nx),2,ny) * spread(dy(1:ny),1,nx)) * dz(k)
end do
do k = 1, nz
  do j = 1, ny
    if (kinds(nx,j,k) <= 0) u(nx:nx+ny,j,k) = u(nx:nx+ny,j,k) + 1
    n = count(kinds(1:nx,j,k) > 0)
    w(1) = sum(w(1:3))
  end do
end do
r = r + mean + n + sum(a)
end subroutine
end module
