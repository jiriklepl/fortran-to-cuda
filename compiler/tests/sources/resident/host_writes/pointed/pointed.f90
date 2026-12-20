module walls
implicit none
integer, allocatable :: xis(:)
real(8), allocatable :: v(:)
integer, allocatable, target :: lefts(:)
integer, pointer :: lp(:) => null()
contains
subroutine shift()
  integer :: i
  do i = 1, size(lp)
    lp(i) = lp(i) + 3
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(xis)
    v(xis(i)) = v(xis(i)) + lefts(i)
  end do
end subroutine
end module
