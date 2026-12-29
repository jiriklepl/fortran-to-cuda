program main
  use work
  implicit none
  integer :: total
  allocate(box%s(n), g(2)%s(n), source=1)
  !$fort enter
  w = 1
  call fill(w)
  call extent(total)
  print '(i0)', total
  call measure(total)
  print '(i0)', total
  w = 1
  call fill(w)
  call by_dummy(total=total, x=w)
  print '(i0)', total
  call fill(box%s)
  call by_component(box, total)
  print '(i0)', total
  call fill(g(2)%s)
  call by_function(total)
  print '(i0)', total
  w = 1
  call fill(w)
  call by_length(total)
  print '(i0)', total
  w = 1
  call fill(w)
  total = sum(make(n))
  print '(i0)', total
  w = 1
  call fill(w)
  call with_entry(w, total)
  print '(i0)', total
  !$fort leave
  !$fort close
end program
