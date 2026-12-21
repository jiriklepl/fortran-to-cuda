module walls
implicit none
type point
  integer :: xi, yj
  real(8) :: flux
  real(8) :: history(3)
  logical :: active
end type
type(point), allocatable :: points(:), others(:)
type(point), allocatable :: grid(:,:)
integer, allocatable :: cell(:), cells(:,:)
integer :: n
contains
subroutine correct(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  u(points(i)%xi, points(i)%yj) = u(points(i)%xi, points(i)%yj) + points(i)%flux
end do
end subroutine
subroutine relax(u)
real(8), contiguous, intent(in) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  points(i)%flux = 0.5d0*points(i)%flux + u(points(i)%xi, points(i)%yj)
end do
end subroutine
subroutine two_lists(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, size(points)
  points(i)%flux = u(points(i)%xi, points(i)%yj)
end do
do i = 1, size(others)
  others(i)%flux = u(others(i)%xi, others(i)%yj)
end do
do i = 1, n
  others(i)%flux = 2*others(i)%flux
end do
end subroutine
subroutine by_index(a, v)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: v(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i)) + v(i)
end do
end subroutine
subroutine shifted(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i) + 1)
end do
end subroutine
subroutine pair(a, v)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: v(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(cell(i)) + v(i)
end do
do i = 1, n
  a(cell(i) + 1) = a(cell(i) + 1) - v(i)
end do
end subroutine
subroutine mixed(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
  a(cell(i)) = a(i)
end do
end subroutine
subroutine computed(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i, k
do i = 1, n
  k = cell(i)
  a(k) = a(k) + 1
end do
end subroutine
subroutine coloured(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: c, l, k
do c = 1, 2
  do l = 1, n
    k = cells(l, c)
    a(k) = a(k) + 1
  end do
end do
end subroutine
subroutine accumulated(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i, k
k = 0
do i = 1, n
  k = k + cell(i)
  a(k) = a(k) + 1
end do
end subroutine
subroutine unsupported(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i
do i = 1, n
  u(i, 0) = sum(points(1:2)%flux)
end do
do i = 1, n
  u(i, 0) = points(i)%history(2)
end do
do i = 1, n
  if (points(i)%active) u(i, 0) = 0
end do
end subroutine
subroutine rank_two_field(u)
real(8), contiguous, intent(inout) :: u(0:,0:)
integer :: i, k
do k = 1, size(grid, 2)
  do i = 1, size(grid, 1)
    u(i, k) = grid(i, k)%flux
  end do
end do
end subroutine
end module
