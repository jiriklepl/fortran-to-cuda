module measures
  implicit none
  integer, parameter :: knd = kind(1.0d0)
  real(knd), allocatable :: u(:,:,:), mass(:)
  integer :: nx, ny, nz
  real(knd) :: dx
contains
  subroutine limits(fastest, nan, cells)
    real(knd), intent(out) :: fastest
    logical, intent(out) :: nan
    integer, intent(out) :: cells
    integer :: i, j, k
    real(knd) :: p
    fastest = 0
    nan = .false.
    cells = 0
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx, 2
          p = abs(u(i,j,k)) / dx   ! speed over spacing
          fastest = max(fastest, p)
          if (p /= p) nan = .true.
          if (p > 1) cells = cells + 1
        end do
      end do
    end do
  end subroutine limits

  real(knd) function total() result(amount)
    integer :: q
    amount = 0
    @LICENSE@
    do q = 1, size(mass)
      amount = amount + mass(q)
    end do
  end function total

  subroutine plain(w)
    real(knd), intent(inout) :: w(:)
    integer :: q
    do q = 1, size(w)
      w(q) = 2 * w(q)
    end do
  end subroutine plain
end module measures
