! One thread assigns a level to a field. The threads of `raise` assign numbers alone.
module columns
implicit none
type :: field
  real(8), allocatable :: a(:,:)
end type
interface assignment(=)
  module procedure set_level
end interface
contains
subroutine set_level(x, level)
type(field), intent(inout) :: x
real(8), intent(in) :: level
integer :: i, j
do j = 1, size(x%a, 2)
  do i = 1, size(x%a, 1)
    x%a(i,j) = level
  end do
end do
end subroutine
real(8) function triple(value)
real(8), intent(in) :: value
triple = 3*value
end function
subroutine raise(q, m, n)
integer, intent(in) :: m, n
real(8), contiguous, intent(inout) :: q(:,:)
integer :: i, j
!$omp parallel do private(i)
do j = 1, m
  do i = 1, n
    q(i,j) = triple(q(i,j))
  end do
end do
end subroutine
end module
