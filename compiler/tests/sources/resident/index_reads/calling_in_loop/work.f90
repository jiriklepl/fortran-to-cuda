module walls
implicit none
integer, allocatable :: cells(:), lefts(:), cnt(:)
real(8), allocatable :: v(:)
integer :: k
contains
subroutine inner()
  integer :: j
  do j = 1, 2
    v(cells(k) + j) = v(lefts(k) + j) + 1.0d0
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(cnt)
    k = cnt(i)
    call inner()
  end do
end subroutine
end module
