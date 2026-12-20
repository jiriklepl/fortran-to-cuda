module components
implicit none
real(8), allocatable :: mask(:,:)
logical :: masked = .false.
contains
subroutine step(c)
real(8), contiguous, intent(inout) :: c(:,:,:)
integer :: m
do m = 1, size(c, 3)
call smooth(c(:,:,m))
end do
call scale(c)
call smooth(c(:,:,2))
call total(c)
end subroutine
subroutine smooth(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, j
do j = 1, size(a, 2)
do i = 2, size(a, 1) - 1
a(i,j) = 0.5d0 * a(i,j) + 0.25d0 * (a(1,j) + a(size(a, 1),j))
end do
end do
end subroutine
subroutine scale(c)
real(8), contiguous, intent(inout) :: c(:,:,:)
integer :: i, j, m
do m = 1, size(c, 3)
do j = 1, size(c, 2)
do i = 1, size(c, 1)
c(i,j,m) = c(i,j,m) * (1 + 0.1d0 * m)
if (masked) c(i,j,m) = c(i,j,m) * mask(i,j)
end do
end do
end do
end subroutine
subroutine total(c)
real(8), intent(in) :: c(:,:,:)
print '(es24.16)', sum(c)
end subroutine
end module
