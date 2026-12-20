program main
use plane
implicit none
real(8) :: rate
integer :: i, k
allocate(a(37, 23), dz(23))
do k = 1, 23
  dz(k) = 0.25d0 * mod(k, 5)
  do i = 1, 37
    a(i, k) = 0.5d0 * mod(3 * i + 7 * k, 9)
  end do
end do
!$fort enter
call flow(rate)
!$fort leave
print '(es25.17)', rate
!$fort close
end program
