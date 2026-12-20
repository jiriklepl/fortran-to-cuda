program main
use faces
implicit none
integer :: k, i
allocate(f % flux(48), f % next(48))
do i = 1, 48
  f % flux(i) = sin(0.3d0 * i)
end do
f % next = f % flux
!$fort enter
do k = 1, 5
  call step()
end do
!$fort leave
print '(2es25.17)', sum(f % flux), sum(f % next)
!$fort close
end program
