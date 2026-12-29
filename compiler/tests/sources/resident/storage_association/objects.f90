module objects
  implicit none
  type cell
    sequence
    real(8) :: x, y
  end type
  type(cell) :: cells(8), local(8), one_cell
  common /overlap/ cells
  equivalence (local(3), one_cell)
end module

module values
  implicit none
  real(8) :: numbers(16)
  common /overlap/ numbers
end module

module solver
  use objects
  use values
  implicit none
contains
  subroutine raise_x(c, n)
    integer, intent(in) :: n
    type(cell), intent(inout) :: c(n)
    integer :: i
    do i = 1, n
      c(i)%x = c(i)%x + 10 * i
    end do
  end subroutine

  subroutine twice(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = x(i) * 2
    end do
  end subroutine

  subroutine show(x, total)
    real(8), intent(in) :: x(:)
    real(8), intent(out) :: total
    total = x(1) + 10 * x(3) + 100 * x(16)
  end subroutine

  subroutine change(c)
    type(cell), intent(inout) :: c(:)
    c%x = c%x + 1
  end subroutine

  subroutine run()
    real(8) :: total
    cells = cell(-1d0, -2d0)
    call raise_x(cells, 8)
    call show(numbers, total)
    print *, int(total)
    call twice(numbers, 16)
    call change(cells)
    call twice(numbers, 16)
    call show(numbers, total)
    print *, int(total)
    local = cell(0d0, 0d0)
    call raise_x(local, 8)
    print *, int(local(3)%x)
    call raise_x(local, 8)
    print *, int(one_cell%x)
  end subroutine
end module
