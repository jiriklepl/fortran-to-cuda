program main
  use fft_dp
  implicit none
  type(solver) :: d
  integer :: v
  d%bcs(:) = 1
  !$fort enter
  call init(d, v)
  !$fort leave
  print *, v, d%bcs(1)
  !$fort close
end program
