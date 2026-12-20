module faces
implicit none
integer, parameter :: we = 1, ea = 2
real(8), allocatable :: u(:,:,:)
integer, allocatable :: kinds(:,:,:)
contains
subroutine through(flows)
real(8), intent(out) :: flows(2)
real(8) :: flux(6)
integer :: j, k, nx
flux = 0
nx = size(u, 1) - 1
if (nx > 1) then
  do k = 1, size(u, 3)
    do j = 1, size(u, 2)
      if (kinds(0,j,k) <= 0) flux(We) = flux(We) + u(0,j,k)
    end do
  end do
end if
!$fort reduction(+: flux)
do k = 1, size(u, 3)
  do j = 1, size(u, 2)
    flux(ea) = flux(ea) - u(nx,j,k)
  end do
end do
flows = flux(1:2)
end subroutine
end module
