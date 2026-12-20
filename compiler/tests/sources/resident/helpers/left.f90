module m
contains
subroutine top(a, act)
real(8), intent(inout) :: a(:)
logical, intent(in) :: act(:)
integer :: i
do i = 1, size(a)
  call newton(a(i))
end do
do i = 2, size(a) - 1
  ! inactive points keep their values
  if (.not. act(i)) cycle
  a(i) = 2 * a(i)
end do
end subroutine
subroutine newton(x)
real(8), intent(inout) :: x
real(8) :: z, z_new
integer :: i
z = x
do i = 1, 100
  z_new = z - (z*z - 2) / (2*z)
  if (z_new < 0) exit
  if (abs(z_new - z) <= 1d-12 * z) then
    z = z_new
    exit
  end if
  z = z_new
end do
x = z
end subroutine
subroutine search(x, found)
real(8), intent(in) :: x(:)
integer, intent(out) :: found
integer :: i
do i = 1, size(x)
  if (x(i) > 0) exit
end do
found = i
end subroutine
end module
