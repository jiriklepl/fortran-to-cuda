module user
use shapes, only: points, weighted
implicit none
real(8), allocatable :: u(:,:,:), w(:)
contains
subroutine sample()
  integer :: i
  do i = 1, size(points)
    w(i) = weighted(points(i), u)
  end do
end subroutine
end module
