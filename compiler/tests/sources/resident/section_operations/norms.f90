module norms
implicit none
integer, parameter :: knd = kind(1d0)
real(knd), allocatable :: r(:,:,:), weight(:,:,:)
integer, allocatable :: counts(:)
contains
real(knd) function maxabs(a) result(res)
real(knd), intent(in) :: a(:,:,:)
res = maxval(abs(a))
end function
subroutine solve(n, rnorm, low, total)
integer, intent(in) :: n
real(knd), intent(out) :: rnorm, low
integer, intent(out) :: total
integer :: it, i
do it = 1, 10
  do i = 1, n
    r(i,1,1) = 2 * r(i,1,1)
  end do
  rnorm = max(maxval(abs(r(1:n,1:n,1:n))), minval(1 - weight, weight > 0))
  low = sum(r)
  if (rnorm < 1) total = sum(counts)
end do
end subroutine
end module
