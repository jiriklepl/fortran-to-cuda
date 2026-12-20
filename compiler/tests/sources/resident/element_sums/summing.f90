program summing
use sums
implicit none
real(8), allocatable :: profile(:), flux(:,:,:), field(:,:,:)
integer :: i, j, k, size_of_call(4), call_number
allocate(profile(0:16), flux(16,16,16), field(16,16,16))
profile = 0
do k = 1, 16
do j = 1, 16
do i = 1, 16
field(i,j,k) = 0.5d0 * mod(i + 2 * j + 3 * k, 7)
flux(i,j,k) = 0.5d0 * (mod(i * j + k, 3) - 1)
enddo
enddo
enddo
! The second call needs more partial sums than the first one left, the others fewer.
size_of_call = [10, 14, 6, 14]
!$fort enter
do call_number = 1, 4
n = size_of_call(call_number)
call exchange(profile, flux, field)
!$fort observe(profile)
print '(a,i0,*(1x,f0.10))', 'profile ', n, profile
enddo
!$fort leave
print '(a,*(1x,f0.10))', 'planes', (sum(field(:,:,k)), k = 1, 16)
!$fort close
end program
