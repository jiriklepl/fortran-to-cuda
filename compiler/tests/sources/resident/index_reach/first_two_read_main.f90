program first_two_read
use m
implicit none
allocate(points(2), v(4))
points(1)%xi = 1
points(1)%left = 3
points(2)%xi = 2
points(2)%left = 4
v = [1, 2, 3, 4]
!$fort enter
call fill()
!$fort leave
print '(4f8.3)', v
!$fort close
end program
