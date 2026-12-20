module grid
implicit none
contains
subroutine smooth(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 2, n
  x(i) = x(i) + 0.5d0 * x(i - 1)
end do
end subroutine
subroutine relax(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 0.25d0 * x(i)
end do
call smooth(x, n)
end subroutine
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = x(i) + 1
end do
call relax(x, n)
end subroutine
! Its loop holds entries only once what it calls is selected.
subroutine stages(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: k
do k = 1, 3
  call relax(x, n)
end do
end subroutine
end module
