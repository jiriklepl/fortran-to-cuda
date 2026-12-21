module fills
implicit none
integer, allocatable :: cells(:)
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 0.5d0 * a(i)
enddo
call fill(a)
end subroutine
subroutine fill(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: l
!$omp parallel do private(l)
do l = 1, size(cells)
a(cells(l)) = a(cells(l) - 1)
enddo
!$omp end parallel do
!$omp parallel private(l)
!$omp do
do l = 1, size(cells)
a(cells(l)) = a(cells(l)) + 1
enddo
!$omp end do
!$omp single
a(1) = 0
!$omp end single
!$omp end parallel
end subroutine
end module
