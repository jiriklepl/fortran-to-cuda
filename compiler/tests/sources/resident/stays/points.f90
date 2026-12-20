module points
implicit none
real(8), allocatable :: a(:), w(:)
contains
subroutine clear(x)
real(8), intent(out) :: x(:)
integer :: i
do i = 1, size(x)
  x(i) = 0
end do
end subroutine
! A loop over points: the host runs it as one piece of host code, and nothing in it asks for arrays again.
subroutine weigh()
integer :: i
do i = 1, size(w)
  if (w(i) < 0) call clear(a)
end do
end subroutine
subroutine advance()
call clear(a)
call weigh()
end subroutine
end module
