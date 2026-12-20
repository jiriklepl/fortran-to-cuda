module grid
implicit none
integer, parameter :: knd = 8
integer :: nx = 6, ny = 5, nz = 4
real(knd), allocatable :: dz(:)
logical, allocatable :: active(:,:,:)
end module

module masked
use grid
implicit none
contains
subroutine remove_mean(a)
real(knd), contiguous, intent(inout) :: a(-1:,-1:,-1:)
integer :: i, j, k
real(knd) :: s(2)
s = 0
!$omp parallel do private(i,j,k) reduction(+:s)
do k = 1, nz
  do j = 1, ny
    do i = 1, nx
      if (active(i,j,k)) s = s + [a(i,j,k) * dz(k), dz(k)]
    end do
  end do
end do
!$omp end parallel do
!$omp parallel do private(i,j,k)
do k = 1, nz
  do j = 1, ny
    do i = 1, nx
      if (active(i,j,k)) a(i,j,k) = a(i,j,k) - s(1) / s(2)
    end do
  end do
end do
!$omp end parallel do
end subroutine
end module
