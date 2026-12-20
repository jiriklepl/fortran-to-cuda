module points
implicit none
type pt
  integer :: xi
  real(8) :: d
end type
type(pt), allocatable, save :: pts(:)
end module
module work
implicit none
real(8), allocatable :: u(:), w(:)
contains
subroutine scatter()
use points, only: up => pts
integer :: i
do i = lbound(up, 1), ubound(up, 1)
  u(up(i)%xi) = w(i) + up(i)%d * size(up, 1)
end do
end subroutine
end module
