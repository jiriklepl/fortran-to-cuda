module stresses
implicit none
type point
  integer :: component, i
  real(8) :: force
end type
type(point), allocatable :: points(:)
real(8) :: limit
contains
subroutine add(u, v)
real(8), contiguous, intent(inout) :: u(:), v(:)
integer :: m
do m = 1, size(points)
  if (points(m)%component == 1) then
    if (points(m)%force > limit) u(points(m)%i) = u(points(m)%i) + points(m)%force
  else
    v(points(m)%i) = v(points(m)%i) + points(m)%force
  end if
end do
end subroutine
subroutine any_kind(u)
real(8), contiguous, intent(inout) :: u(:)
integer :: m
do m = 1, size(points)
  if (points(m)%force > limit) u(points(m)%i) = 0
end do
end subroutine
end module
