module rules
use lists
implicit none
contains
subroutine both(scale)
real(8), intent(in) :: scale
integer :: k
do k = 1, size(lower)
  lower(k)%ustar = scale * table(2,1)%points(k)%ustar
end do
end subroutine
subroutine firsts(u)
real(8), intent(inout) :: u(:)
integer :: i
do i = 1, 3
  u(i) = table(i,1)%points(1)%ustar
end do
end subroutine
subroutine normals(u)
real(8), intent(inout) :: u(:)
integer :: k
do k = 1, size(u)
  u(k) = table(1,1)%points(k)%pad(2)
end do
end subroutine
end module
