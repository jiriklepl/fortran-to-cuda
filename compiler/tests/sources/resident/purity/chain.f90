module chain
  use m, only: fill, w
  implicit none
contains
  subroutine step(total)
    real(8), intent(out) :: total
    call fill(w, 9)
    total = twice(1.0d0)
    total = total + get_value(2)
    total = total + read_value(1)
  end subroutine

  elemental function twice(x) result(value)
    real(8), intent(in) :: x
    real(8) :: value
    value = x * 2
  end function

  elemental function get_value(i) result(value)
    integer, intent(in) :: i
    real(8) :: value
    real(8) :: values(9)
    call copy_values(values)
    value = values(i)
  end function

  pure subroutine copy_values(y)
    real(8), intent(out) :: y(:)
    integer :: j
    do j = 1, size(y)
      y(j) = w(j)
    end do
  end subroutine

  impure elemental function read_value(i) result(value)
    integer, intent(in) :: i
    real(8) :: value
    value = w(i)
  end function
end module
