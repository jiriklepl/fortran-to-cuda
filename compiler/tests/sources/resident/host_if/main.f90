program main
  use work
  implicit none
  integer :: total
  allocate(w(n), source=-1)
  total = 0
  d%k = 1
  !$fort enter
  call fill(w, 2)
  if (first_w() > 0) total = 9
  print '(i0)', total

  w = -1
  call fill(w, 2)
  call fill(d%s, -5)
  if (negative(d%k)) d%s(1,1) = 4
  if (first_w() > 0) d%s(1,1) = 9
  print '(i0)', d%s(1,1)

  w = -1
  call fill(w, 2)
  if (total == 9) goto 20
  total = -1
20 if (total < 0) deallocate(w)
  if (first_w() < 0) deallocate(w)
  print '(i0)', w(1)
  !$fort leave
  !$fort close
end program
