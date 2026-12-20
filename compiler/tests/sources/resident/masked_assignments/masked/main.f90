program main
use masked
implicit none
integer :: i, j, k, n
allocate(q(6, 5, 4), kind_of_cell(6, 5, 4))
do k = 1, 4
  do j = 1, 5
    do i = 1, 6
      q(i, j, k) = sin(0.1d0 * (i + 7 * j + 31 * k))
      kind_of_cell(i, j, k) = mod(i + j + k, 3)
    end do
  end do
end do
!$fort enter
do n = 1, 3
  call step()
end do
!$fort leave
print '(es25.17)', sum(q)
!$fort close
end program
