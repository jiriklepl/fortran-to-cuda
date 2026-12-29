program main
  use m
  implicit none
  real(8) :: total
  w = -1
  !$fort enter
  call step(total)
  !$fort leave
  print *, int(total)
  !$fort close
end program
