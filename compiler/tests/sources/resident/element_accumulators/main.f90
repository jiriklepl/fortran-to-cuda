program main
use faces
implicit none
real(8) :: flows(2)
integer :: i, j, k
allocate(u(0:8, 7, 5), kinds(0:8, 7, 5))
do k = 1, 5
  do j = 1, 7
    do i = 0, 8
      u(i, j, k) = 0.25d0 * mod(3 * i + 5 * j + 7 * k, 11)
      kinds(i, j, k) = mod(i + j * k, 3) - 1
    end do
  end do
end do
!$fort enter
call through(flows)
!$fort leave
print '(2es25.17)', flows
!$fort close
end program
