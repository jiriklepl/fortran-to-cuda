module m
  implicit none
  real(8) :: w(9)
contains
  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 * i
    end do
  end subroutine

  subroutine step(total)
    real(8), intent(inout) :: total
    call fill(w, 9)
    total = peek(w)
  end subroutine

  pure function peek(x) result(value)
    real(8), intent(in) :: x(:)
    real(8) :: value
    value = x(2)
  end function
end module
