program main
  use m
  integer :: total
  w=-5
  call register()
  !$fort enter
  call step(total)
  !$fort leave
  !$fort close
  print '(i0)', total
end program
