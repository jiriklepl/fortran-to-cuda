module state
implicit none
private
public :: u, n, relax, show, deeper, tune, peek, drop
integer :: n
real(8), allocatable :: u(:), hidden(:)
contains
subroutine relax()
integer :: i
do i = 1, n
hidden(i) = 0.5d0 * (hidden(i) + u(i))
enddo
end subroutine
pure subroutine show(total)
real(8), intent(out) :: total
total = sum(u)
end subroutine
pure subroutine deeper(total)
real(8), intent(out) :: total
call show(total)
end subroutine
subroutine tune()
!$omp single
u(1) = 0
!$omp end single
end subroutine
pure subroutine peek(total)
real(8), intent(out) :: total
total = hidden(1)
end subroutine
subroutine drop()
!$omp single
deallocate(u)
!$omp end single
end subroutine
end module
module work
use state, only: w => u, n, relax, show, deeper, tune, peek, drop
implicit none
contains
subroutine step(a, total)
real(8), contiguous, intent(inout) :: a(:)
real(8), intent(out) :: total
real(8) :: u(3)
integer :: i
do i = 1, n
w(i) = w(i) + a(i)
enddo
call relax()
call show(total)
call deeper(total)
call tune()
call peek(total)
call cpu_time(total)
u = total
a(1) = u(1)
end subroutine
subroutine finish()
call drop()
end subroutine
subroutine maybe(wanted)
logical, intent(in) :: wanted
if (wanted) call drop()
end subroutine
subroutine unless_empty()
if (w(1) > 0) call drop()
end subroutine
end module
