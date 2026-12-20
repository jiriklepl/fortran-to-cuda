module sweeps
implicit none
integer :: kind_of_sweep = 1
real(8) :: total
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
call sweep(a)
end subroutine
subroutine sweep(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: d
if (kind_of_sweep == 1) then
  do d = 1, 3
    call relax(a)
    call ends(a)
  end do
else
  call old(a)
end if
call report(d)
end subroutine
subroutine ends(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
end subroutine
subroutine old(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
total = 0
!$omp parallel do reduction(+: total)
do i = 1, size(a)
total = total + a(i)
enddo
!$omp end parallel do
a(1) = total
end subroutine
subroutine report(d)
integer, intent(in) :: d
print *, d
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i)
enddo
end subroutine
end module
