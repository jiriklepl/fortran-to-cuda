program main
use fills
implicit none
integer :: i, j
allocate(field(8, 6), plane(8, 6))
do j = 1, 6
  do i = 1, 8
    field(i, j) = sin(0.7d0 * i + 0.3d0 * j)
  end do
end do
!$fort enter
call fill()
!$fort leave
print '(es25.17)', sum(real(plane, 8), mask=plane > -1)
!$fort close
end program
