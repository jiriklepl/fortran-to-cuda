program main
use cells
implicit none
integer :: i, j, k
allocate(a(0:11, 9, 8), mask(0:11, 9, 8))  ! the first axis starts at 0
do k = 1, 8
  do j = 1, 9
    do i = 0, 11
      a(i, j, k) = sin(0.3d0 * i + 0.7d0 * j + 1.1d0 * k)
      mask(i, j, k) = mod(i * i + 3 * j + 5 * k, 4) - 1
    end do
  end do
end do
!$fort enter
call smooth()
!$fort leave
print '(es25.17)', sum(a), sum(a * a)
!$fort close
end program
