program interpolating_rank_two
use walls
implicit none
integer :: i, j, k, first
allocate(points(0:2, -1:0), u(12), w(0:2, -1:0))
u = [(0.5d0 * i, i = 1, 12)]
do k = -1, 0
  do i = 0, 2
    first = merge(0, 1, i == 1 .and. k == -1)
    points(i, k)%n = mod(i + 2 * (k + 2), 3) + 1
    allocate(points(i, k)%ip(first:points(i, k)%n))
    do j = first, points(i, k)%n
      points(i, k)%ip(j) = stencil_point( &
        1 + mod(i + 3 * (k + 2) + 2 * j, 12), 0.25d0 * (i + j + k + 2))
    end do
  end do
end do
!$fort enter
call interpolate()
!$fort leave
print '(6f10.4)', w
deallocate(points(2, 0)%ip)
allocate(points(2, 0)%ip(4))
points(2, 0)%n = 4
points(2, 0)%ip = [(stencil_point(j + 6, 0.125d0 * j), j = 1, 4)]
!$fort enter
call interpolate()
!$fort observe(w)
print '(6f10.4)', w
points(0, -1)%ip(1)%coef = 4
points(1, 0)%ip(1)%xi = 12
call interpolate()
!$fort leave
print '(6f10.4)', w
!$fort close
end program
