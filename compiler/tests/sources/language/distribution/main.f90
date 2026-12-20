program main
use products
implicit none
integer :: i, j
allocate(a(37, 53), x(37), y(37), tmp(53), r(53), s(37), q(53))
do i = 1, 53
  do j = 1, 37
    a(j, i) = sin(0.1d0 * j + 0.37d0 * i)
  end do
  r(i) = cos(0.2d0 * i)
end do
do j = 1, 37
  x(j) = 1d0 / j
end do
!$fort enter
call atax()
call bicg()
!$fort leave
print '(es25.17)', sum(y), sum(tmp), sum(s), sum(q)
!$fort close
end program
