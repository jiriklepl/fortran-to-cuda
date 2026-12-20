module plane
implicit none
real(8), allocatable :: a(:,:), dz(:)
contains
subroutine flow(rate)
real(8), intent(out) :: rate
integer :: k
rate = 0
do k = 1, size(a, 2)
  rate = rate + sum(a(:,k)) * dz(k)
end do
end subroutine
end module
