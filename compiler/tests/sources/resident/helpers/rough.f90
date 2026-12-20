module rough
implicit none
real(8) :: nu = 1d-5
type point
  integer :: xi
  real(8) :: ustar
  logical :: fixed
end type
type(point), allocatable :: points(:)
real(8), allocatable :: visc(:)
contains
subroutine step(u)
real(8), intent(in) :: u(:)
integer :: i, xi
do i = 1, size(points)
  xi = points(i)%xi
  call rough_ustar(points(i)%ustar, u(xi))
  if (u(xi) > 1) then
    continue
  else
    visc(xi) = nu * points(i)%ustar
  end if
end do
end subroutine
subroutine rough_ustar(ustar, vel)
real(8), intent(inout) :: ustar
real(8), intent(in) :: vel
real(8) :: previous, zl
integer :: i
if (nu > 0) then
  ustar = sqrt(nu * vel)
  if (ustar > 1) return
end if
i = 0
zl = 0
do
  i = i + 1
  previous = ustar
  zl = zl + (vel - zl) / 2
  ustar = ustar + (vel * 0.4d0 / log(2 + zl) - ustar) / 2
  if (abs(ustar - previous) < 1d-6) exit
  if (i >= 30 .or. zl > 1d4) exit
end do
if (i >= 30) ustar = 0
end subroutine
end module
