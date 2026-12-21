module driver
implicit none
contains
subroutine interpolate(uu)
  use walls, only: pp => points, w, interpolate_one => interp_point
  real(8), intent(in) :: uu(:)
  integer :: i
  !$omp parallel do
  do i = 1, size(pp)
    w(i) = interpolate_one(pp(i), uu)
  end do
  !$omp end parallel do
end subroutine
end module
