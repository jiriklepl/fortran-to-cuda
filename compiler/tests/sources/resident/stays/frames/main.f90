program main
use frames
implicit none
integer :: step, i
allocate(domains(1), u(64))
domains(1)%every = 2
do i = 1, 64
  u(i) = cos(0.1d0 * i)
end do
!$fort enter
do step = 1, 4
  call advance(step)
end do
!$fort leave
print '(es25.17)', sum(u)
!$fort close
end program
