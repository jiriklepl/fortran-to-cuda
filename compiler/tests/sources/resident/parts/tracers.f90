module tracers
implicit none
real(8), allocatable :: tracer(:,:,:), change(:,:,:), mean(:,:), sums(:,:,:), totals(:)
integer, allocatable :: wall_i(:), wall_j(:)
integer :: n, count
contains
subroutine advance(dt)
real(8), intent(in) :: dt
integer :: s
do s = 1, count
call tendency(change(:,:,s), tracer(:,:,s))
call sources
call add(tracer(:,:,s), change(:,:,s), dt)
end do
call record(dt)
call average
contains
subroutine sources
integer :: i, j, p
do j = 1, n
do i = 1, n
change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s
end do
end do
do p = 1, size(wall_i)
change(wall_i(p),wall_j(p),s) = change(wall_i(p),wall_j(p),s) + 0.5d0 * tracer(wall_i(p),wall_j(p),s)
end do
end subroutine
end subroutine
subroutine record(weight)
real(8), intent(in) :: weight
integer :: s
do s = 1, count
totals(s) = totals(s) + weight * volume(tracer(:,:,s))
end do
sums = sums + tracer * weight
end subroutine
real(8) function volume(t) result(res)
real(8), contiguous, intent(in) :: t(0:,0:)
integer :: i, j
res = 0
!$omp parallel do private(i,j) reduction(+:res)
do j = 1, n
do i = 1, n
res = res + t(i,j)
end do
end do
!$omp end parallel do
end function
subroutine tendency(c, t)
real(8), contiguous, intent(out) :: c(0:,0:)
real(8), contiguous, intent(in) :: t(0:,0:)
integer :: i, j
do j = 1, n
do i = 1, n
c(i,j) = t(i-1,j) + t(i+1,j) + t(i,j-1) + t(i,j+1) - 4 * t(i,j)
end do
end do
end subroutine
subroutine add(t, c, dt)
real(8), contiguous, intent(inout) :: t(0:,0:)
real(8), contiguous, intent(in) :: c(0:,0:)
real(8), intent(in) :: dt
integer :: i, j
do j = 1, n
do i = 1, n
t(i,j) = t(i,j) + dt * c(i,j)
end do
end do
end subroutine
subroutine average
integer :: i, j, s
do s = 1, count
do j = 1, n
do i = 1, n
mean(i,j) = mean(i,j) + tracer(i,j,s) / count
end do
end do
end do
end subroutine
end module
