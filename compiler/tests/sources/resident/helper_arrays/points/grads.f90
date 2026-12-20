module grads
implicit none
type TIBPoint
  integer :: xi, yj, zk
end type
type(TIBPoint), allocatable :: ScalFlIBPoints(:)
real(8), allocatable :: Viscosity(:,:,:), Visc2(:)
contains
pure recursive function TIBPoint_Interpolate(IBP, U, lb) result(val)
  type(TIBPoint), intent(in) :: IBP
  integer, intent(in) :: lb
  real(8), intent(in) :: U(lb:,lb:,lb:)
  real(8) :: val
  val = U(IBP%xi, IBP%yj, IBP%zk)
end function
pure recursive function TIBPoint_Viscosity(IBP, V) result(val)
  type(TIBPoint), intent(in) :: IBP
  real(8), intent(in) :: V(-1:,-1:,-1:)
  real(8) :: val
  val = TIBPoint_Interpolate(IBP, V, -1)
end function
subroutine SubgridStresses()
  integer :: i
  do i = 1, size(ScalFlIBPoints)
    Visc2(i) = TIBPoint_Viscosity(ScalFlIBPoints(i), Viscosity) &
             + 10 * TIBPoint_Interpolate(ScalFlIBPoints(i), Viscosity, -2)
  end do
end subroutine
end module
