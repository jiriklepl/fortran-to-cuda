program main
  use frames
  implicit none
  allocate(d%s(64,1), other%s(64,1), source=-5d0)
  !$fort enter
  call run()
  !$fort leave
  !$fort close
end program
