program helper_loop_non_one
use walls
implicit none
integer :: i
allocate(points(8), nb(2, 8), v(-2:20))
v = [(0.5d0 * i, i = -2, 20)]
do i = 1, 8
  points(i) = point(2 * i)
  nb(1, i) = 2 * i + 2
  nb(2, i) = 2 * i + 4
end do
!$fort enter
call fill()
!$fort leave
print '(23f8.3)', v
nb(1, 3) = points(3)%xi - lbound(v, 1) + 1
!$fort enter
call fill()
!$fort leave
print '(23f8.3)', v
nb(1, 3) = points(2)%xi - lbound(v, 1) + 1
!$fort enter
call fill()
!$fort leave
print '(23f8.3)', v
!$fort close
end program
