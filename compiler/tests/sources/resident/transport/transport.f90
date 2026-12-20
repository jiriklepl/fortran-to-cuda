module transport
implicit none
logical, allocatable :: open_face(:,:)
real(8), allocatable :: slope(:,:)
contains
subroutine advect(s2, s, u, dz)
real(8), contiguous, intent(inout) :: s2(-1:,-1:)
real(8), contiguous, intent(in) :: s(-1:,-1:), u(-1:,-1:), dz(0:)
real(8) :: az(0:ubound(dz, 1))
real(8) :: sl, sr, flux
integer :: i, k, n, m
n = ubound(s, 1) - 2
m = ubound(s, 2) - 2
az = 1 / dz
if (.not. allocated(slope)) allocate(slope(0:n, m))
do k = 1, m
do i = 0, n
if (u(i,k) > 0) then
sr = s(i+1,k) - s(i,k)
sl = s(i,k) - s(i-1,k)
else
sr = s(i,k) - s(i+1,k)
sl = s(i+1,k) - s(i+2,k)
end if
slope(i,k) = limited(sl, sr)
end do
end do
do k = 1, m
do i = 0, n
if (open_face(i,k)) then
if (u(i,k) > 0) then
flux = u(i,k) * (s(i,k) + slope(i,k) / 2)
else
flux = u(i,k) * (s(i+1,k) + slope(i,k) / 2)
end if
s2(i,k) = s2(i,k) - az(k) * flux
s2(i+1,k) = s2(i+1,k) + az(k) * flux
end if
end do
end do
end subroutine
subroutine take(s, s2)
real(8), contiguous, intent(inout) :: s(-1:,-1:)
real(8), contiguous, intent(in) :: s2(-1:,-1:)
integer :: i, k
do k = lbound(s, 2), ubound(s, 2)
do i = lbound(s, 1), ubound(s, 1)
s(i,k) = s(i,k) + 0.1d0 * s2(i,k)
end do
end do
end subroutine
pure real(8) function limited(sl, sr, delta) result(res)
real(8), intent(in) :: sl, sr
real(8), intent(in), optional :: delta
real(8) :: d
d = 2
if (present(delta)) d = delta
if (sl * sr > 0) then
res = sign(min(2 * abs(sr), d * abs(sl), (abs(sl) + 2 * abs(sr)) / 3), sl)
else
res = 0
end if
end function
end module
