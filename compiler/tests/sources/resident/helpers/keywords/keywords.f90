module k
implicit none
contains
subroutine entry(a, n)
  real(8), intent(inout) :: a(:)
  integer, intent(in) :: n
  integer :: i
  do i = 1, n
    a(i) = subtract(y=0.25d0, x=twice(y=a(i)))
  end do
end subroutine entry

pure real(8) function twice(y)
  real(8), intent(in) :: y
  twice = 2 * y
end function twice

pure real(8) function subtract(x, y)
  real(8), intent(in) :: x, y
  subtract = x - y
end function subtract
end module k
