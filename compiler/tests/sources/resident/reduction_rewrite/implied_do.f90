program implied_do
  use solve
  implicit none
  real(8) :: bnorm, r(1,1,1)

  nx = 1
  ny = 1
  nz = 1
  allocate(a(1,1,1), b(1,1,1))
  a = 0
  b = 3
  call residual(bnorm, r)
  print *, calls, bnorm
end program
