program main
  use m
  implicit none
  integer, parameter :: n = 64
  real(8) :: a(n), b(n)
  character(16) :: action
  integer :: i
  call get_command_argument(1, action)
  a = [(i, i = 1, n)]
  allocate(last%u(n), last%extra(n))
  !$fort stay
  do i = 1, 3
    call run(a, b, n, action)
  end do
  !$fort end stay
  !$fort close
  print '(4f12.2)', b(1), sum(b), last%u(1), last%extra(1)
end program
