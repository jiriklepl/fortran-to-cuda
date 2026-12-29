module kinds
  implicit none
  type point
    real(8) :: v
  end type
end module
module frames
  use kinds, only: joint => point
  implicit none
  type container
    type(joint), allocatable :: items(:)
  end type
  type(container), target :: b(2)
contains
  subroutine fill_plain(x, n)
    integer :: n, i
    type(joint), target :: x(:)
    do i = 1, n
      x(i)%v = 2
    end do
  end subroutine
  subroutine run()
    type(container) :: copy
    allocate(b(1)%items(64))
    b(1)%items%v = -5
    call fill_plain(b(1)%items, 64)
    copy = b(1)
    call fill_plain(b(1)%items, 64)
    b(1) = copy
  end subroutine
end module
