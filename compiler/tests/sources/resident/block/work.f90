module work
  implicit none
  integer, parameter :: n = 64
  type frame
    real(8), allocatable :: s(:)
  end type
  real(8) :: w(n)
contains
  subroutine fill(o, n)
    type(frame), intent(inout) :: o
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      o%s(i) = o%s(i) + 2
    end do
  end subroutine
  subroutine set_values(x)
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 + i
    end do
  end subroutine
end module
