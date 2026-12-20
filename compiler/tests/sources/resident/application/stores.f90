module stores
type :: profile
  real(8) :: mean = 0
contains
  procedure :: save => profile_save
end type
type :: frame
contains
  procedure :: save => frame_save
end type
type :: store
  type(profile) :: profiles
end type
type :: output
  type(store) :: kept
end type
contains
subroutine step(self, a)
class(output), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = a(i) + 1
enddo
call self%kept%profiles%save(a)
end subroutine
pure subroutine profile_save(self, a)
class(profile), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
self%mean = sum(a) / size(a)
end subroutine
subroutine frame_save(self, a)
class(frame), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 0
enddo
end subroutine
end module
