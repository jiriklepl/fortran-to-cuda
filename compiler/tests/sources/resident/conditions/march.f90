
program march
  use levels
  implicit none
  real(8), allocatable :: u(:,:,:), line(:)
  integer :: step, i, j, old, new
  n = 40
  allocate(u(0:n+1, 0:n+1, 2), line(n))
  line = 1
  do j = 0, n+1
    do i = 0, n+1
      u(i,j,1) = sin(0.2d0*i) * cos(0.1d0*j)
      u(i,j,2) = 0
    end do
  end do
  old = 1
  new = 2
  !$fort enter
  do step = 1, 6
    call blend(u, new, old)
    old = new
    new = 3 - old
  end do
  ! One level blended with itself: every point reads neighbours that the same nest changes.
  call blend(u, 1, 1)
  call blend(u, 2, 1)
  ! A whole array, every second element of it, a part of it, and nothing of it.
  call double(line)
  call double(line(1:n:2))
  call double(line(2:n-1))
  call double(line(1:0))
  ! The whole array again: what the host did to its parts is what the device goes on from.
  call double(line)
  !$fort leave
  print '(3es24.16)', sum(u(:,:,1)), sum(u(:,:,2)), sum(line)
  !$fort close
end program
