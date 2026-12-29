module data
  implicit none
  real(8) :: all(64), range(64), size(64), maxval(64), w(64)
end module

module operations
  implicit none
contains
  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 + i
    end do
  end subroutine

  subroutine increment(x)
    real(8), intent(inout) :: x
    x = x + 1
  end subroutine

  subroutine double_values(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = x(i) * 2
    end do
  end subroutine
end module
