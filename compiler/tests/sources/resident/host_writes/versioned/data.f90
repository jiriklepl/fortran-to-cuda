module data
implicit none
type point
  integer :: xi
  real(8) :: dist
end type
type(point), allocatable :: points(:)
real(8), allocatable :: u(:), w(:)
end module
