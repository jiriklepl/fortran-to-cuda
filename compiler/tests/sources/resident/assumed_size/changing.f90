module changing
  implicit none
contains
  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2.0d0 + i
    end do
  end subroutine

  subroutine read_second(x, total)
    real(8), intent(in) :: x(*)
    real(8), intent(out) :: total
    total = x(2)
  end subroutine

  subroutine write_second(x)
    real(8), intent(inout) :: x(*)
    x(2) = 100
  end subroutine

  subroutine double(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 * x(i)
    end do
  end subroutine
end module
