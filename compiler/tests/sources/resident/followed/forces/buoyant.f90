program buoyant
use gases, only: gas, species, raise, sum_rates
use forces, only: buoyancy, w, scalar
implicit none
integer :: i
real(8) :: total
allocate(species(3), w(4), scalar(4))
do i = 1, 3
  species(i) = gas(i, 1d0 * i, 10d0 * i, [100d0 * i, 1000d0 * i])
end do
w = 0
scalar = 1
!$fort enter
call raise()
call buoyancy()
call raise()
call sum_rates(total)
!$fort leave
print '(4f10.2)', w
print '(f10.2)', total
print '(3f10.2)', species%eps
!$fort close
end program
