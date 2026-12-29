program main
  use frames
  implicit none
  !$fort enter
  call run()
  !$fort leave
  !$fort close
  print *, int(b(1)%items(1)%v)
end program
