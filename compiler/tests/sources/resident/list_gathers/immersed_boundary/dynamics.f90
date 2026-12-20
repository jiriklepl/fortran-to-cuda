module dynamics
use kinds
implicit none
real(knd), allocatable :: visc(:,:,:), sv(:)
contains
subroutine viscous()
  use ImmersedBoundary, only: Up => UIBPoints, TIBPoint_Viscosity
  integer :: i
  !$omp parallel do
  do i = 1, size(Up)
    sv(i) = TIBPoint_Viscosity(Up(i), visc)
  end do
  !$omp end parallel do
end subroutine
end module
