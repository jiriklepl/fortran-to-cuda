program main
  use work
  implicit none
  allocate(a(1000), box, other)
  a = 0
  !$fort enter
  call step()
  !$fort leave
  print *, a(1)
  !$fort close
end program
