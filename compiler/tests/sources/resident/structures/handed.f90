module walls
implicit none
type point
  integer :: xi
  real(8) :: flux
end type
type(point), allocatable :: points(:)
integer :: n
contains
subroutine kept(u)
real(8), contiguous, intent(inout) :: u(:)
integer :: i
do i = 1, n
  u(points(i)%xi) = points(i)%flux
end do
end subroutine
subroutine handed(objects, u)
type(point), intent(inout) :: objects(:)
real(8), contiguous, intent(in) :: u(:)
integer :: i
do i = 1, n
  objects(i)%flux = u(objects(i)%xi)
end do
end subroutine
end module
