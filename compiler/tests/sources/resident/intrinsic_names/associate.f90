program main
  use operations
  use data
  implicit none
  real(8) :: total
  !$fort enter
  call fill(all, 64)
  call fill(w, 64)
  associate (all => w(1:3))
    total = all(1)
  end associate
  !$fort leave
  print *, total
  !$fort close
end program
