module work
implicit none
integer, allocatable :: a(:)
type box
contains
  procedure, nopass :: foo => touch
end type
type other
  procedure(touch), pointer, nopass :: foo
end type
contains
subroutine touch()
  integer :: i
  do i = 1, size(a)
    a(i) = a(i) + 1
  end do
end subroutine
subroutine step()
  type(box) :: obj
  call obj%foo()
end subroutine
end module
