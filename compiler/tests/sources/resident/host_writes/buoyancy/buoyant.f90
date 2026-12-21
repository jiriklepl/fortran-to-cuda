program buoyant
use gases
use forces
implicit none
integer :: n
allocate(species(3), w(4), scalar(4))
do n = 1, 3
  species(n)%id = n
  species(n)%eps = n
end do
w = 0
scalar = 1
!$fort enter
call bump()
call buoyancy()
!$fort leave
print '(4f6.2)', w
!$fort close
end program
