module driver
implicit none
contains
subroutine interpolate()
  use walls, only: points, w, interp
  integer :: i
  do i = 1, size(points)
    w(i) = interp(i)
  end do
end subroutine
end module
