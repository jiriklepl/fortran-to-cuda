module types
implicit none
type t
  real :: total(3)
contains
  procedure :: add
  procedure :: peak
end type
type(t) :: state
contains
subroutine add(self, w)
  class(t), intent(inout) :: self
  real, intent(in) :: w(3)
  self%total = self%total + w
end subroutine
function peak(self) result(p)
  class(t), intent(in) :: self
  real :: p
  p = maxval(self%total)
end function
end module
module sel
use types
implicit none
contains
subroutine step(w, out)
  real :: w(3), out
  integer :: k
  do k = 1, 3
    state%total(k) = 0
  end do
  do k = 1, 3
    call state%add(w)
  end do
  out = state%peak()
end subroutine
end module
