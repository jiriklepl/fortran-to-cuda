program main
  use work
  allocate(a(1000))
  a = 0
  !$fort enter
  call step()
  !$fort leave
  !$fort close
  print '(i0)', a(1)
end program
