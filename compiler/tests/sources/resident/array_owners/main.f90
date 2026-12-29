program main
  use frames
  implicit none
  allocate(al)
  p => g(1)
  allocate(d%s(64,1), al%s(64,1), p%s(64,1), g(2)%s(64,1), other%s(64,1), source=-5d0)
  !$fort enter
  call run()
  !$fort leave
  !$fort close
end program
