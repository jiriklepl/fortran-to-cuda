program main
use held
implicit none
integer :: k
allocate(current % flux(40), current % other(40))
current % flux = 1
current % other = 0.5d0
!$fort enter
do k = 1, 3
  call run(40)
end do
!$fort leave
print '(2es25.17)', sum(current % flux), sum(current % other)
!$fort close
end program
