program main
  use m
  implicit none
  integer, parameter :: n = 64
  real(8) :: a(n,n), total
  type(sframe) :: d
  character(16) :: action
  call get_command_argument(1, action)
  a = 1
  allocate(d%s(n,n), source=-5d0)
  !$fort stay
  call step(a, d, n, total, action)
  !$fort end stay
  !$fort close
  print *, int(total)
end program
