program main
use points
use work
implicit none
integer :: i
allocate(pts(0:29), u(40), w(0:29))
do i = 0, 29
  pts(i) = pt(mod(7 * i, 40) + 1, 0.5d0 * i)
  w(i) = sin(0.4d0 * i)
end do
u = 0
!$fort enter
call scatter()
!$fort leave
print '(es25.17)', sum(u * [(i, i = 1, 40)])
!$fort close
end program
