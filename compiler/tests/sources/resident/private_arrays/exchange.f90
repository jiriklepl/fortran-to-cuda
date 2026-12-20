module exchange
implicit none
integer, parameter :: knd = 8
integer :: btype(6) = [1, 0, 0, 1, 0, 0]
contains
subroutine smooth(u, flag, dir)
real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
integer, dimension(-2:,-2:,-2:), intent(in) :: flag
integer, intent(in) :: dir
real(knd), parameter :: w1 = 9._knd/32, w3 = -1._knd/32
integer :: i, j, k, n(3)
logical :: open_lo, open_hi
real(knd) :: tmp(-2:ubound(u,dir))
logical :: act(-2:ubound(u,dir))
n = ubound(u) - 3
open_lo = btype(2*dir-1) == 1
open_hi = btype(2*dir) == 1
if (dir == 1) then
  !$omp parallel do private(i, j, k, tmp, act)
  do k = 1, n(3)
    do j = 1, n(2)
      tmp = u(:,j,k)
      act = flag(:,j,k) <= 0
      call line(u(:,j,k), tmp, act)
    end do
  end do
  !$omp end parallel do
else
  !$omp parallel do private(i, j, k, tmp, act)
  do k = 1, n(3)
    do i = 1, n(1)
      tmp = u(i,:,k)
      act = flag(i,:,k) <= 0
      call line(u(i,:,k), tmp, act)
    end do
  end do
  !$omp end parallel do
end if
contains
  subroutine line(new, tmp, act)
    real(knd), intent(inout) :: new(-2:)
    real(knd), intent(in) :: tmp(-2:)
    logical, intent(inout) :: act(-2:)
    integer :: m
    real(knd) :: d
    if (.not. open_lo) act(-2:0) = .false.
    if (.not. open_hi) act(n(dir)+1:) = .false.
    do m = 1, n(dir)
      if (.not. act(m)) cycle
      d = 0
      if (act(m-1)) then
        d = d + w1 * (tmp(m-1) - tmp(m))
        if (act(m-2) .and. act(m-3)) d = d + w3 * (tmp(m-3) - tmp(m))
      end if
      if (act(m+1)) then
        d = d + w1 * (tmp(m+1) - tmp(m))
        if (act(m+2) .and. act(m+3)) d = d + w3 * (tmp(m+3) - tmp(m))
      end if
      new(m) = tmp(m) + d
    end do
  end subroutine line
end subroutine
end module
