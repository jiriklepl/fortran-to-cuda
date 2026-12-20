module filters
implicit none
integer, parameter :: knd = 8
contains
subroutine smooth(u, flag, dir)
real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
integer, dimension(-2:,-2:,-2:), intent(in) :: flag
integer, intent(in) :: dir
real(knd), parameter :: w(-1:1) = [0.25_knd, 0.5_knd, 0.25_knd]
real(knd) :: s
integer :: i, j, k, ii, n1, n2, n3
real(knd) :: tmp(-2:ubound(u,dir))
n1 = ubound(u,1) - 3
n2 = ubound(u,2) - 3
n3 = ubound(u,3) - 3
if (dir == 1) then
  !$omp parallel do private(i, j, k, ii, s, tmp)
  do k = 1, n3
    do j = 1, n2
      tmp = u(:,j,k)
      do i = 1, n1
        if (flag(i,j,k) == 0) then
          s = 0
          do ii = i-1, i+1
            s = s + w(ii-i) * tmp(ii)
          end do
          u(i,j,k) = s
        end if
      end do
    end do
  end do
  !$omp end parallel do
else
  !$omp parallel do private(i, j, k, ii, s, tmp)
  do k = 1, n3
    do i = 1, n1
      tmp = u(i,:,k)
      do j = 1, n2
        if (flag(i,j,k) == 0) then
          s = 0
          do ii = j-1, j+1
            s = s + w(ii-j) * tmp(ii)
          end do
          u(i,j,k) = s
        end if
      end do
    end do
  end do
  !$omp end parallel do
end if
end subroutine
end module
