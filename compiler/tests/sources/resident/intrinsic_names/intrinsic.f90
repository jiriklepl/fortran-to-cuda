program main
  use operations
  use data
  implicit none
  real(8) :: total
  !$fort enter
  call fill(w, 64)
  call fill(all, 64)
  call fill(size, 64)
  call fill(maxval, 64)
  block
    intrinsic size, maxval
    real(8) :: all
    total = size(w)
    total = maxval(w)
    all = 7
    total = all
  end block
  !$fort leave
  print *, total
  !$fort close
end program
