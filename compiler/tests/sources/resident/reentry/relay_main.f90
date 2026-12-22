program main
  use m
  implicit none
  allocate(a(1000))
  a = 0
  !$fort enter
  call step()
  !$fort leave
  print '(i0)', a(1)
  !$fort close
end program
