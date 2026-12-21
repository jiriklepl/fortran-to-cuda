program implied_do
  use lines
  implicit none
  real :: u(0:2,2)

  nmod = 0
  u = 3.
  call smooth(u,2,2)
  print *, nmod, u(1,2), u(2,2)
end program
