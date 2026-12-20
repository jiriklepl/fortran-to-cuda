module walls
implicit none
integer, parameter :: knd = 8
real(knd) :: viscosity = 1e-5_knd
integer :: calls = 0
type point
  integer :: xi
  real(knd) :: distx, disty, distz, ustar
end type
type(point), allocatable :: points(:)
real(knd), allocatable :: visc(:)
contains
subroutine viscs(u)
real(knd), intent(in) :: u(:)
integer :: i, xi
real(knd) :: dist(3), vel(3), wall
do i = 1, size(points)
  xi = points(i)%xi
  dist = [points(i)%distx, points(i)%disty, points(i)%distz]
  vel = [u(xi), 0.5_knd * u(xi), 0._knd]
  call flat_visc(wall, points(i)%ustar, dist, vel)
  visc(i) = wall
end do
end subroutine

subroutine flat_visc(wall, ustar, distvect, uvect)
real(knd), intent(out) :: wall
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: distvect(3), uvect(3)
real(knd) :: vel, dist
if (viscosity <= 0) then
  ustar = 0
  wall = 0
  return
end if
call flat_stress(ustar, distvect, uvect, vel, dist)
if (vel > 0) then
  wall = ustar**2 * dist / vel
else
  wall = viscosity
end if
end subroutine

subroutine flat_stress(ustar, distvect, uvect, tan_vel, distance, tan_vect)
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: distvect(3), uvect(3)
real(knd), optional, intent(out) :: tan_vel, distance, tan_vect(3)
real(knd) :: vel, dist
dist = norm2(distvect)
vel = norm2(uvect)
if (vel /= 0) call flat_ustar(ustar, vel, dist)
if (present(tan_vel)) tan_vel = vel
if (present(distance)) distance = dist
if (present(tan_vect)) tan_vect = uvect
end subroutine

subroutine flat_ustar(ustar, vel, dist)
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: vel, dist
real(knd) :: previous
integer :: i
i = 0
do
  i = i + 1
  previous = ustar
  ustar = vel / (log(dist * previous / viscosity) / 0.4_knd + 5.5_knd)
  if (abs(ustar - previous) / abs(ustar) < 1e-4_knd) exit
  if (i >= 50) then
    ustar = 0
    exit
  end if
end do
end subroutine

subroutine counted(wall)
real(knd), intent(out) :: wall
calls = calls + 1
wall = 0
end subroutine
end module
