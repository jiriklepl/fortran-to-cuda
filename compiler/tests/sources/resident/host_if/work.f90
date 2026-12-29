module work
  implicit none
  integer, parameter :: n = 64
  integer, allocatable :: w(:)
  type data
    integer :: s(n, 1), k
  end type
  type(data) :: d
contains
  subroutine fill(x, value)
    integer, intent(out) :: x(n)
    integer, intent(in) :: value
    integer :: i
    do i = 1, n
      x(i) = value
    end do
  end subroutine

  pure integer function first_w()
    first_w = w(1)
  end function

  pure logical function negative(x)
    integer, intent(in) :: x
    negative = x < 0
  end function
end module
