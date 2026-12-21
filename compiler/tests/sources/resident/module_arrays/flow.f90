module flow
implicit none
integer, parameter :: we = 1, ea = 2
integer :: kinds(2)
real(8), allocatable :: u(:)
contains
subroutine step(a)
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
  if (wall(i)) a(i) = a(i) + u(i)
end do
if (kinds(we) == 3) then
  do i = 1, size(a)
    a(i) = 2 * a(i)
  end do
end if
end subroutine
pure logical function wall(i)
integer, intent(in) :: i
wall = (kinds(we) == 1 .and. i > 2) .or. kinds(ea) == 1
end function
end module
