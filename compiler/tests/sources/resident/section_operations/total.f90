program run
  use fields, only: x
  use m, only: total
  implicit none
  double precision :: t
  allocate(x(3))
  x = [1.0d0, 1.0d-9, 2.0d-9]
  call total(t)
  print '(es24.16)', t
end program run
