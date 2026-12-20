
program filtering
  use filters
  implicit none
  real(knd), allocatable :: u(:,:,:)
  integer, allocatable :: flag(:,:,:)
  integer :: sweep, i, j, k
  allocate(u(-2:20, -2:14, -2:11), flag(-2:20, -2:14, -2:11))
  do k = -2, 11
    do j = -2, 14
      do i = -2, 20
        u(i,j,k) = sin(0.3d0*i) + 0.01d0*j*k
        flag(i,j,k) = merge(1, 0, mod(i + 2*j + 3*k, 7) == 0)
      end do
    end do
  end do
  !$fort enter
  do sweep = 1, 3
    call smooth(u, flag, 1)
    call smooth(u, flag, 2)
  end do
  !$fort leave
  print '(es24.16)', sum(u), sum(u*u), u(5, 4, 3)
  !$fort close
end program
