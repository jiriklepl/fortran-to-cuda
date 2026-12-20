module frames
implicit none
type :: frame
  integer :: every = 1, written = 0
contains
  procedure :: save => frame_save
end type
type(frame), allocatable :: domains(:)
real(8), allocatable :: u(:)
contains
subroutine frame_save(this, field, step)
class(frame), intent(inout) :: this
real(8), intent(in) :: field(:)
integer, intent(in) :: step
integer :: due
due = this%written
do while ((due + 1) * this%every <= step)
  due = due + 1
end do
if (due > this%written) then
  this%written = due
  print '(i4,es25.17)', step, sum(field)
end if
end subroutine
! A loop over the frames that a step saves, each by its own procedure.
subroutine save_frames(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(domains)
  call domains(i)%save(u, step)
end do
end subroutine
subroutine advance(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call save_frames(step)
end subroutine
end module
