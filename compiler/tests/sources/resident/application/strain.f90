module strain
implicit none
contains
subroutine norms(u, v)
real(8), contiguous, intent(in) :: u(:,:)
real(8), contiguous, intent(inout) :: v(:,:)
real(8) :: a(2,2), s
integer :: i, j, ii, jj
do j = 2, size(u, 2) - 1
do i = 2, size(u, 1) - 1
a(1,1) = u(i+1,j) - u(i-1,j)
a(2,1) = u(i,j+1) - u(i,j-1)
a(1,2) = u(i+1,j+1) - u(i-1,j-1)
a(2,2) = u(i-1,j+1) - u(i+1,j-1)
s = 0
do jj = 1, 2
do ii = 1, 2
s = s + a(ii,jj)**2
end do
end do
if (s < 0) stop 'a negative norm'
v(i,j) = s
end do
end do
end subroutine
end module
