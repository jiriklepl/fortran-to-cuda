program check
  use lines
  use expose
  implicit none
  real :: u(0:2,2)
  u = 3.
  call smooth(u,2,2)
  print *, calls
end program
