program main
  use changing
  implicit none
  integer, parameter :: n = 100000
  real(8), target :: w(n)
  real(8) :: total
  w = -1
  !$fort enter
  call fill(w, n)
  call read_second(w, total)
  call write_second(w)
  call double(w, n)
  !$fort leave
  print '(i0,1x,i0)', nint(total), nint(w(2) + w(3))
  !$fort close
end program
