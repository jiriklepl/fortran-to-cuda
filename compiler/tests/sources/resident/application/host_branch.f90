module walls
implicit none
real(8) :: viscosity = 1
integer :: model = 1
contains
subroutine fail(text)
character(*), intent(in) :: text
print *, text
stop 1
end subroutine
pure recursive subroutine gradient(g, depth)
real(8), intent(out) :: g
integer, intent(in) :: depth
g = depth
if (depth > 0) call gradient(g, depth - 1)
end subroutine
subroutine stress(u, v, rough)
real(8), contiguous, intent(in) :: u(:), rough(:)
real(8), contiguous, intent(inout) :: v(:)
real(8) :: g
integer :: i
do i = 1, size(u)
if (rough(i) > 0) then
v(i) = u(i) / rough(i)
else
if (viscosity <= 0) then
call fail('The wall needs a viscosity or a roughness.')
end if
if (model == 2) then
call gradient(g, 2)
v(i) = u(i) * viscosity + g
else if (model == 3) then
print *, 'model three'
v(i) = 0
else
v(i) = u(i) * viscosity
end if
end if
if (model < 0) stop 'no such model'
end do
end subroutine
subroutine checked(u, v)
real(8), contiguous, intent(in) :: u(:)
real(8), contiguous, intent(inout) :: v(:)
integer :: i
do i = 1, size(u)
if (u(i) < 0) call fail('A negative value.')
v(i) = sqrt(u(i))
end do
end subroutine
end module
