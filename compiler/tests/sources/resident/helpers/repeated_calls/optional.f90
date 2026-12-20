module work
implicit none
contains
subroutine scale(x, f)
real(8), intent(inout) :: x
real(8), intent(in), optional :: f
if (present(f)) then
  x = x * f
else
  x = 2 * x
end if
end subroutine

subroutine run(a, b, n)
integer, intent(in) :: n
real(8), intent(inout) :: a(n), b(n)
integer :: i
do i = 1, n
  call scale(a(i))
end do
do i = 1, n
  call scale(b(i))
end do
end subroutine
end module
