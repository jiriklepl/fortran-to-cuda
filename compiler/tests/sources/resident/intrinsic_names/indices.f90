program main
  use operations
  use data
  implicit none
  integer :: indices(2)
  integer :: total
  !$fort enter
  call fill(indices, 2)
  call fill(size, 64)
  total = sum(size(indices))
  !$fort leave
  print *, total
  !$fort close
end program
