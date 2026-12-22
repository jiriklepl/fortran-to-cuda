module user
use walls
implicit none
contains
subroutine interpolate()
  integer :: i
  do i = 1, size(points)
    w(i) = interp(i)
  end do
end subroutine
end module
