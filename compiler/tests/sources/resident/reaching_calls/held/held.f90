module held
implicit none
type :: profile
  real(8), allocatable :: flux(:), other(:)
end type
type(profile) :: current
contains
subroutine double(v)
real(8), intent(inout) :: v(:)
integer :: i
do i = 1, size(v)
  v(i) = 2 * v(i)
end do
end subroutine
subroutine triple(v, n)
integer, intent(in) :: n
real(8), intent(inout) :: v(n)
integer :: i
do i = 1, n
  v(i) = 3 * v(i)
end do
end subroutine
! An entry of its own names the components.
subroutine smooth(n)
integer, intent(in) :: n
integer :: i
do i = 1, n
  current % other(i) = current % other(i) + 0.25d0 * current % flux(i)
end do
end subroutine
subroutine run(n)
integer, intent(in) :: n
call smooth(n)
call double(current % flux)
call double(current % flux(2:n-1))
call triple(current % other(2:n-1), n-2)
end subroutine
end module
