! kernels
module native_carried_module
  implicit none
  integer, parameter :: knd = kind(1.0d0)
contains
  ! kernel
  subroutine native_carried(arr, value, nx, ny, nz)
    real(knd), contiguous, intent(inout) :: arr(:,:,:)
    real(knd), intent(in) :: value
    integer, intent(in) :: nx, ny, nz
    real(knd) :: part
    integer :: i, j, k

    ! Each element hands a part of what it has by then to the next one along the middle loop.
    do k = 1, nz
      do j = 1, ny - 1
        do i = 1, nx
          part = arr(i,j,k) / value
          arr(i,j,k) = arr(i,j,k) - part
          arr(i,j+1,k) = arr(i,j+1,k) + part
        end do
      end do
    end do

    ! Each plane takes from the one before, along the first loop.
    do k = 2, nz
      do j = 1, ny
        do i = 1, nx
          arr(i,j,k) = arr(i,j,k) + arr(i,j,k-1) / value
        end do
      end do
    end do
  end subroutine native_carried
end module native_carried_module
