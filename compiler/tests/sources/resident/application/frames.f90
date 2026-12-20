module frames
integer :: n
type, abstract :: frame
  integer :: number = 0
contains
  procedure :: save => frame_save
  procedure(fill_interface), deferred :: fill
end type
abstract interface
  subroutine fill_interface(self, a)
    import :: frame
    class(frame), intent(inout) :: self
    real(8), contiguous, intent(in) :: a(:)
  end subroutine
end interface
type, extends(frame) :: plane
  real(8) :: kept = 0
contains
  procedure :: fill => plane_fill
end type
type(plane) :: planes(2)
type :: record
contains
  procedure :: save => record_save
  procedure :: fill => record_fill
end type
contains
subroutine step(a, due)
real(8), contiguous, intent(inout) :: a(:)
logical, intent(in) :: due
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
call save_all(a, due)
end subroutine
subroutine save_all(a, due)
real(8), contiguous, intent(in) :: a(:)
logical, intent(in) :: due
integer :: i
do i = 1, size(planes)
call planes(i)%save(a, due)
enddo
end subroutine
subroutine frame_save(self, a, due)
class(frame), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
logical, intent(in) :: due
if (due) then
self%number = self%number + 1
call self%fill(a)
end if
end subroutine
subroutine plane_fill(self, a)
class(plane), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
self%kept = a(1)
end subroutine
subroutine record_save(self, a, due)
class(record), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
logical, intent(in) :: due
if (due) a(1) = 0
end subroutine
subroutine record_fill(self, a)
class(record), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
a(1) = 0
end subroutine
end module
