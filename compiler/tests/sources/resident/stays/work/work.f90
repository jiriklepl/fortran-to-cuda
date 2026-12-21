module work
implicit none
contains
subroutine scale(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 2 * x(i) + 1
end do
end subroutine
! The stay it opens goes on in its caller.
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
!$fort enter
call scale(x, n)
end subroutine
end module
