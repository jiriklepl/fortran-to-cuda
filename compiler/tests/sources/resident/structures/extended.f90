module sources
implicit none
type :: grid_volume
  integer :: xi, yj
end type
type, extends(grid_volume) :: flux_volume
  real(8) :: flux
end type
type, extends(flux_volume) :: heat_volume
end type
type(heat_volume), allocatable :: heat(:)
contains
subroutine add_sources(t)
real(8), contiguous, intent(inout) :: t(:,:)
integer :: i
associate (x => t, src => heat)
do i = 1, size(src)
associate (xi => src(i)%xi, yj => src(i)%yj)
x(xi, yj) = x(xi, yj) + src(i)%flux
end associate
end do
end associate
end subroutine
end module
