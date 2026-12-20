module tables
implicit none
type stencil_point
  integer :: xi
  real(8) :: coef
end type
type point
  integer :: n
  type(stencil_point), allocatable :: ip(:)
end type
type(point), allocatable :: points(:)
end module

module walls
use tables, only: stencil_point
implicit none
type held
  integer :: n
  type(stencil_point), pointer :: ip(:)
end type
type(held), allocatable :: points(:)
real(8), allocatable :: u(:), w(:)
contains
subroutine interpolate()
  use tables, only: far => points
  use tables
  integer :: i, j
  real(8) :: s
  do i = 1, size(points)
    s = 0
    do j = 1, points(i)%n
      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
    end do
    w(i) = s
  end do
end subroutine
end module
