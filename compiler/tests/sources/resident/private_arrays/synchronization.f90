program synchronization
  use lines
  implicit none
  real :: u(0:2,2)

  u = 3.
  call smooth(u,2,2)
  if (any(u(1,:) /= 9.) .or. any(u(2,:) /= 3.)) error stop
end program
