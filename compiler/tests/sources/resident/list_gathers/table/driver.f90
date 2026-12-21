module driver
implicit none
contains
subroutine interpolate()
  use walls, only: points, w
  use outer, only: twice
  integer :: i
  do i = 1, size(points)
    w(i) = twice(i)
  end do
end subroutine
end module
