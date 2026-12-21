program main
  use work
  implicit none
  allocate(a(1000))
  a = 0
  !$fort enter
  call step(1)
  !$fort leave
  print '(i0)', a(1)
  !$fort enter
  call step(2)
  !$fort leave
  print '(i0)', a(1)
  !$fort close
end program
