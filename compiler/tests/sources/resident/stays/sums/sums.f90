module sums
implicit none
real(8), allocatable :: a(:), b(:)
contains
! Made for the threads of a construct elsewhere.
subroutine add(x, y)
real(8), intent(inout) :: x(:)
real(8), intent(in) :: y(:)
integer :: i
!$omp do
do i = 1, size(x)
  x(i) = x(i) + y(i)
end do
!$omp end do
end subroutine
subroutine stage()
!$omp parallel
call add(a, b)
!$omp end parallel
end subroutine
subroutine advance()
integer :: i
do i = 1, size(b)
  b(i) = 0.5d0 * b(i) + 1
end do
call stage()
end subroutine
end module
