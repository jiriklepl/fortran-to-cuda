program main
  use work
  implicit none
  real(8) :: w(64), total
  w = -5
  !$fort enter
  call run(w)
  !$fort leave
  !$fort enter
  call field(total)
  !$fort leave
  print *, int(total)
  !$fort close
end program
