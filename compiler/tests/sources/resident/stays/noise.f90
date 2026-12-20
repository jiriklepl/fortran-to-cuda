module noise
!$ use omp_lib
implicit none
real(8), allocatable :: a(:), b(:)
contains
! Each thread adds a value of its own: which team runs it changes what it computes.
subroutine stir(x)
real(8), intent(inout) :: x(:)
integer :: i, tid
tid = 0
!$ tid = omp_get_thread_num()
!$omp do
do i = 1, size(x)
  x(i) = x(i) + tid
end do
!$omp end do
end subroutine
subroutine mix()
!$omp parallel
call stir(a)
!$omp end parallel
end subroutine
subroutine advance()
integer :: i
do i = 1, size(b)
  b(i) = 0.5d0 * b(i) + 1
end do
call mix()
end subroutine
end module
