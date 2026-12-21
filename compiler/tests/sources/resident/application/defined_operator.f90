module ops
implicit none
integer, allocatable :: a(:)
interface operator(.foo.)
  module procedure touch
end interface
contains
integer function touch(x)
  integer, intent(in) :: x
  integer :: i
  do i = 1, size(a)
    a(i) = x
  end do
  touch = x
end function
subroutine step()
  integer :: i, k
  do i = 1, size(a)
    a(i) = a(i) + 1
  end do
  k = .foo. 1
  call mpi_ping()
  call missing()
end subroutine
end module
