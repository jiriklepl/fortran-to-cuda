module ibpoint_types
use kinds
implicit none
type tinterpolationpoint
  integer :: xi, yj, zk
  real(knd) :: coef
end type
type tibpoint
  integer :: xi, yj, zk
  integer :: interp
  type(tinterpolationpoint), allocatable :: intpoints(:)
end type
end module

module immersedboundary
use kinds
use ibpoint_types
implicit none
private
public :: tibpoint, tibpoint_interpolate, tibpoint_viscosity, &
          uibpoints, vibpoints, wibpoints
type(tibpoint), allocatable :: uibpoints(:), vibpoints(:), wibpoints(:)
contains
pure recursive function TIBPoint_Interpolate(IBP,U,lb) result(Uint)
  real(knd) :: Uint
  type(TIBPoint),intent(in) :: IBP
  integer,intent(in) :: lb
  real(knd),dimension(lb:,lb:,lb:),intent(in) :: U
  integer :: i
  Uint = 0
  do i=1,IBP%interp
    Uint = Uint + IBP%IntPoints(i)%coef * U(IBP%IntPoints(i)%xi,&
                                            IBP%IntPoints(i)%yj,&
                                            IBP%IntPoints(i)%zk)
  end do
end function TIBPoint_Interpolate
pure recursive function TIBPoint_Viscosity(IBP,Viscosity) result(src)
  real(knd) :: src
  type(TIBPoint),intent(in) :: IBP
  real(knd),intent(in) :: Viscosity(-1:,-1:,-1:)
  src = TIBPoint_Interpolate(IBP,Viscosity,-1)
end function TIBPoint_Viscosity
end module
