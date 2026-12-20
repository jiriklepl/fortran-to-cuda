module user
use data
use shapes, only: weighted
implicit none
contains
subroutine scale()
  integer :: i
  do i = 1, size(points)
    points(i)%dist = points(i)%dist * 2
  end do
end subroutine
subroutine sample()
  integer :: i
  do i = 1, size(points)
    w(i) = weighted(points(i), u)
    if (w(i) < 0) stop 'neg'
  end do
end subroutine
end module
