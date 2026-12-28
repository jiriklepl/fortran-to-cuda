program stepping
use steps
implicit none
integer, parameter :: m = 12

! The bounds of a call are those of the one before, or others.
integer, parameter :: sizes(6) = [40, 40, 24, 24, 24, 32]
real(8), allocatable :: s(:,:)
integer :: call, k, l

! A step reads the row after its last.
allocate(s(maxval(sizes) + 1, m))
do l = 1, m
  do k = 1, size(s, 1)
    s(k,l) = sin(0.4d0 * k) + 0.1d0 * l
  end do
end do
!$fort enter
do call = 1, size(sizes)
  call step(s, sizes(call), m)
end do
!$fort leave
print '(es24.16)', s
!$fort close
end program
