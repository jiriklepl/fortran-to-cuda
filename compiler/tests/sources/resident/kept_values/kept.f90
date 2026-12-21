module kept
implicit none
integer :: nx = 8, ny = 6, nz = 4
type reference
integer :: kind = 1
real(8) :: value = 0.25d0
end type
type(reference) :: ref
contains
subroutine fix(pr, set_value)
real(8), intent(inout) :: pr(:,:,:)
logical, intent(in) :: set_value
integer :: i, j, k
real(8) :: mean
mean = 0
if (ref%kind == 1) then
!$fort reduction(+: mean)
do k = 1, nz
do j = 1, ny
do i = 1, nx
mean = mean + pr(i,j,k)
end do
end do
end do
mean = mean / (nx*ny*nz)
end if
if (set_value) then
ref%value = mean
mean = 0
else if (ref%kind /= 0) then
mean = mean - ref%value
end if
! The field is left as it is where there is nothing to take off.
if (mean /= 0) then
do k = 1, nz
do j = 1, ny
do i = 1, nx
pr(i,j,k) = pr(i,j,k) - mean
end do
end do
end do
end if
end subroutine
subroutine grow(pr, by)
real(8), intent(inout) :: pr(:,:,:)
real(8), intent(in) :: by
integer :: i, j, k
do k = 1, nz
do j = 1, ny
do i = 1, nx
pr(i,j,k) = pr(i,j,k) * by + 0.125d0 * i
end do
end do
end do
end subroutine
end module
