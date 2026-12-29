module work
  implicit none
  integer, parameter :: n = 64
  integer :: w(n)
  type frame
    integer, allocatable :: s(:)
  end type
  type(frame) :: g(2), box
contains
  subroutine fill(x)
    integer, intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 + i
    end do
  end subroutine

  subroutine measure(total)
    integer, intent(out) :: total
    integer :: room(w(1))
    total = size(room)
  end subroutine

  subroutine extent(total)
    integer, intent(out) :: total
    integer :: room(size(w))
    total = size(room)
  end subroutine

  subroutine by_dummy(x, total)
    integer, intent(in) :: x(:)
    integer, intent(out) :: total
    integer :: room
    dimension room(x(1))
    total = size(room)
  end subroutine

  subroutine by_component(f, total)
    type(frame), intent(in) :: f
    integer, intent(out) :: total
    integer :: room(f%s(1))
    total = size(room)
  end subroutine

  pure integer function first_of(f)
    type(frame), intent(in) :: f
    first_of = f%s(1)
  end function

  subroutine by_function(total)
    integer, intent(out) :: total
    integer :: room(first_of(g(2)))
    total = size(room)
  end subroutine

  pure subroutine by_length(total)
    integer, intent(out) :: total
    character(len=w(1)) :: text
    total = len(text)
  end subroutine

  function make(value) result(made)
    integer, intent(in) :: value
    integer :: made(w(1))
    made = value
  end function

  subroutine with_entry(x, total)
    integer, intent(inout) :: x(n)
    integer, intent(out) :: total
    integer :: room(x(1)), i
    total = size(room)
    do i = 1, n
      x(i) = x(i) + 1
    end do
  end subroutine
end module
