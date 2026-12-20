
program smoother
  use smooth
  implicit none
  real(8), allocatable :: a(:,:,:)
  integer :: calls, call_number, i, j, k
  character(32) :: argument
  call get_command_argument(1, argument)
  read(argument, *) calls
  n = 24
  allocate(a(n+2, n, n))
  do k = 1, n
    do j = 1, n
      do i = 1, n+2
        a(i,j,k) = sin(0.3d0*i) + 0.01d0*j*k
      end do
    end do
  end do
  !$fort enter
  do call_number = 1, calls
    call twice(a)
  end do
  !$fort leave
  print '(es24.16)', sum(a)
  !$fort close
end program
