module flow
implicit none
real(8), allocatable :: u(:), w(:)
real(8) :: beta(3) = [0.5d0, 0.25d0, 0.125d0]
contains
subroutine axpy(y, x, a)
real(8), intent(inout) :: y(:)
real(8), intent(in) :: x(:)
real(8), intent(in) :: a
integer :: i
do i = 1, size(y)
  y(i) = y(i) + a * x(i)
end do
end subroutine
subroutine grow()
integer :: i
do i = 1, 3
  beta(i) = 2 * beta(i) + 1
end do
end subroutine
real(8) function total()
integer :: i
total = 0
!$fort reduction(+: total)
do i = 1, size(w)
  total = total + w(i)
end do
end function
! Host code that reaches an entry, and reads beta after it.
subroutine peek(k)
integer, intent(in) :: k
call axpy(u, w, 1d0)
w(1) = beta(k)
end subroutine
subroutine stage(k)
integer, intent(in) :: k
call grow()
call axpy(u, w, beta(k))
call peek(k)
w(2) = total()
end subroutine
end module
