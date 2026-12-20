program deeper_reading
use walls
implicit none
integer :: i
allocate(points(8), nb(2, 8), v(20))
v = [(0.5d0 * i, i = 1, 20)]
do i = 1, 8
  points(i) = point(2 * i)
  nb(1, i) = 2 * i - 1
  nb(2, i) = 2 * i + 1
end do
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
nb(1, 3) = points(3)%xi
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
nb(1, 3) = points(2)%xi
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
!$fort close
end program
