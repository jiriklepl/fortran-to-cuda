program main
use writers
implicit none
integer :: step, i
allocate(outputs(1), u(64))
outputs(1)%every = 2
call start_writers()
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
