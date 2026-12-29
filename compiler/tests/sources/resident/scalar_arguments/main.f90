program main
  use work
  implicit none
  real(8), target :: w(n)
  real(8), pointer :: sc, elem => null()
  real(8), pointer :: p(:) => null()
  real(8) :: total
  type(frame) :: v, runs(2)
  allocate(v%s(n), runs(2)%s(n), source=-5d0)
  w = -5
  sc => w(3)
  elem => w(3)
  p => w
  !$fort enter
  call fill(w)
  total = sum(twice(w))
  print '(i0)', int(total)
  w = -5
  call fill(w)
  total = maxval(twice(w(:)))
  print '(i0)', int(total)
  w = -5
  call fill(w)
  call raise_it(x=w)
  call double_values(w)
  print '(i0)', int(w(1) + w(2))
  w = -5
  call fill(w)
  total = look_at(sc)
  print '(i0)', int(total)
  w = -5
  call fill(w)
  total = sum(twice(p))
  print '(i0)', int(total)
  w = -5
  call fill(w)
  call raise_it(elem)
  call double_values(w)
  print '(i0)', int(w(3))
  call fill(v%s)
  total = sum(.twice. v%s)
  print '(i0)', int(total)
  call fill(runs(2)%s)
  runs(2)%s = amount(1d0)
  call double_values(runs(2)%s)
  print '(i0)', int(runs(2)%s(1) + runs(2)%s(2))
  !$fort leave
  !$fort close
end program
