module sums
implicit none
integer :: n
contains
subroutine exchange(profile, flux, field)
real(8), contiguous, intent(inout) :: profile(0:), field(:,:,:)
real(8), contiguous, intent(in) :: flux(:,:,:)
integer :: i, j, k, l
real(8) :: part
do l = 0, 1
!$fort reduction(+: profile)
do k = 1 + l, n - 1, 2
do j = 1, n
do i = 1, n
if (flux(i,j,k) > 0) then
part = flux(i,j,k) * field(i,j,k)
profile(k) = profile(k) + part
field(i,j,k) = field(i,j,k) - part
field(i,j,k+1) = field(i,j,k+1) + part
end if
enddo
enddo
enddo
enddo
end subroutine
end module
