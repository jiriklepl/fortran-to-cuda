program overflow
  use lines
  implicit none
  real :: u(0:2,2)

  u = 3.
  u(1,1) = huge(1.)
  call smooth(u,2,2)
  print *, u(2,1), u(2,2)
end program
