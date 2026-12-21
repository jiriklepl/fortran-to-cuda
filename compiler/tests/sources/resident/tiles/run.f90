program run
use tiled
implicit none
integer, parameter :: n = 30
real(8), allocatable :: u(:,:), du(:,:), dv(:,:)
integer :: i, j
allocate(u(0:n+1,0:n+1), du(n,n), dv(n,n))
do j = 0, n + 1
  do i = 0, n + 1
    u(i,j) = sin(0.1d0 * i) + cos(0.2d0 * j)
  end do
end do
du = -1
dv = -1
!$fort enter
call differences(u, du, n)
! A step that is not positive gives the tiles no iteration: the joined loop would have some.
tn = -4
call differences(u, dv, n)
!$fort leave
print '(2es25.17)', sum(du), sum(dv)
!$fort close
end program
