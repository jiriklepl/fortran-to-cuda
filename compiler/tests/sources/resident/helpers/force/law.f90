module law
implicit none
private
public :: stress, speed
contains
subroutine stress(u, s, distance, tangent)
real(8), intent(in) :: u(3)
real(8), intent(inout) :: s
real(8), optional, intent(out) :: distance, tangent(3)
integer :: i
s = 0
do i = 1, 3
  if (u(i) < 0) cycle
  s = s + u(i)
end do
if (s > 100) return
if (present(distance)) distance = 2 * s
if (present(tangent)) tangent = u / 2
s = s + 1
end subroutine
function speed(u) result(v)
real(8), intent(in) :: u(3)
real(8) :: v
integer :: i
v = 0
do i = 1, 3
  if (u(i) < 0) exit
  v = v + u(i)
end do
end function
end module
