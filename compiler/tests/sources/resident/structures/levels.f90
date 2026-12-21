module grids
implicit none
type level_t
  integer :: nx
  real(8) :: weight
end type
type(level_t), allocatable :: levels(:)
contains
subroutine smooth(level, a)
integer, intent(in) :: level
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, levels(level)%nx
  a(i) = a(i) * levels(level)%weight
end do
end subroutine
end module
