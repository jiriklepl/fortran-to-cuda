program graded
use grads
implicit none
integer :: i
allocate(ScalFlIBPoints(3), Visc2(3), Viscosity(4,4,4))
ScalFlIBPoints = [TIBPoint(-1,0,1), TIBPoint(0,1,-1), TIBPoint(1,-1,0)]
Viscosity = reshape([(real(i,8), i=1,64)], [4,4,4])
!$fort enter
call SubgridStresses()
!$fort leave
print '(3f8.1)', Visc2
!$fort close
end program
