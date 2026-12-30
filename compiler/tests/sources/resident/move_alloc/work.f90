module work
  implicit none
  integer, allocatable :: a(:)
  type token
    integer :: id = 1
  end type
  type(token), allocatable :: box, other
contains
  subroutine step()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call move_alloc(box, other)
  end subroutine
end module
