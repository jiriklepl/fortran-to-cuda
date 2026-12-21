module addressed
use iso_c_binding
implicit none
type frame
  real(4), allocatable :: buffer(:)
end type
type(frame), target :: last
real(8), allocatable :: u(:)
contains
subroutine fill(this, field)
type(frame), intent(inout) :: this
real(8), intent(in) :: field(:)
integer :: i
do i = 1, size(field)
  this%buffer(i) = real(field(i), 4)
end do
end subroutine
recursive subroutine write_frame(pointer) bind(C)
type(c_ptr), value :: pointer
type(frame), pointer :: this
call c_f_pointer(pointer, this)
print '(es16.8)', sum(this%buffer)
end subroutine
subroutine advance()
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call fill(last, u)
call write_frame(c_loc(last))
end subroutine
end module
