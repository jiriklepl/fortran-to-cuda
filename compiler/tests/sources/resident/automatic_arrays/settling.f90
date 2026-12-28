module settling
implicit none
integer :: nx, ny, nz
real(8), allocatable :: dx(:), dy(:), dz(:)
contains
subroutine settle(scalars, speed, count)
integer, intent(in) :: count
real(8), dimension(-2:,-2:,-2:,1:), contiguous, intent(inout) :: scalars
real(8), intent(in) :: speed
real(8), dimension(nx,ny,nz) :: flux
integer :: i, j, k, l
do l = 1, count
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        flux(i,j,k) = speed * scalars(i,j,k+1,l) * dx(i) * dy(j)
      end do
    end do
  end do
  do k = 1, nz-1
    do j = 1, ny
      do i = 1, nx
        scalars(i,j,k+1,l) = scalars(i,j,k+1,l) - flux(i,j,k) / (dx(i)*dy(j)*dz(k+1))
        scalars(i,j,k,l) = scalars(i,j,k,l) + flux(i,j,k) / (dx(i)*dy(j)*dz(k))
      end do
    end do
  end do
end do
end subroutine
end module
