module tally
real(8) :: total(4)
contains
subroutine add(t, x)
  real(8), intent(inout) :: t
  real(8), intent(in) :: x
  t = t + x
end subroutine
subroutine note(x)
  real(8), intent(in) :: x
  call add(total(1), x)
end subroutine
subroutine own(x, y)
  real(8), intent(in) :: x
  real(8), intent(inout) :: y
  real(8) :: t
  t = 0
  call add(t, x)
  call add(y, t)
end subroutine
subroutine s(a, b, n)
  integer, intent(in) :: n
  real(8), intent(inout) :: a(:), b(:)
  integer :: i
  do i = 1, n
    call note(a(i))
  end do
  do i = 1, n
    call own(a(i), b(i))
  end do
end subroutine
end module
