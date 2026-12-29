module work
  implicit none
  integer, parameter :: n = 64
  type frame
    real(8), allocatable :: s(:)
  end type
  type amount
    real(8) :: delta
  end type
  interface operator(.twice.)
    module procedure twice
  end interface
  interface assignment(=)
    module procedure increase
  end interface
contains
  subroutine fill(x)
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 + i
    end do
  end subroutine

  elemental real(8) function twice(x)
    real(8), intent(in) :: x
    twice = 2 * x
  end function

  elemental subroutine raise_it(x)
    real(8), intent(inout) :: x
    x = x + 1
  end subroutine

  subroutine double_values(x)
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 * x(i)
    end do
  end subroutine

  real(8) function look_at(x)
    real(8), intent(in) :: x
    look_at = x
  end function

  elemental subroutine increase(x, by)
    real(8), intent(inout) :: x
    type(amount), intent(in) :: by
    x = x + by%delta
  end subroutine
end module
