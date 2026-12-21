module heat
implicit none
real(8), allocatable :: extra(:,:), absent(:,:)
logical :: warm = .false.
contains
subroutine step(u, t, w)
real(8), contiguous, intent(inout) :: u(:,:), w(:,:)
real(8), contiguous, intent(in) :: t(:,:)
integer :: i, j
do j = 2, size(u, 2) - 1
do i = 2, size(u, 1) - 1
w(i,j) = 0.25d0 * (u(i-1,j) + u(i+1,j) + u(i,j-1) + u(i,j+1))
if (warm) w(i,j) = w(i,j) + 0.5d0 * t(i,j) + extra(i,j)
if (warm) then
w(i,j) = w(i,j) + absent(i,j)
end if
end do
end do
do j = 2, size(u, 2) - 1
do i = 2, size(u, 1) - 1
u(i,j) = w(i,j)
end do
end do
end subroutine
subroutine spread(u, t)
real(8), contiguous, intent(inout) :: u(:,:)
real(8), contiguous, intent(in) :: t(:,:)
integer :: i, j
do j = 1, size(u, 2)
do i = 1, size(u, 1)
if (warm) u(i,j) = u(i,j) + t(i,j) / size(t, 1)
end do
end do
end subroutine
subroutine add(u, t)
real(8), contiguous, intent(inout) :: u(:,:)
real(8), contiguous, intent(in) :: t(:,:)
integer :: i, j
do j = 1, size(t, 2)
do i = 1, size(t, 1)
u(i,j) = u(i,j) + 0.125d0 * t(i,j)
end do
end do
end subroutine
end module
