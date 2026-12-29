module storage
  implicit none
  type cell
    sequence
    real(8) :: x(64), y(64)
  end type
  type(cell) :: c
  real(8) :: first(64), second(64), joined(128)
  common /values/ first, second, c
  equivalence (first, joined)
end module
module solver
  use storage
  implicit none
contains
  subroutine run()
    integer :: i
    do i = 1, 64
      second(i) = joined(i + 64) + 1
    end do
    do i = 1, 64
      first(i) = second(i)
    end do
    do i = 1, 64
      c%x(i) = c%x(i) + c%y(i)
    end do
  end subroutine
end module
