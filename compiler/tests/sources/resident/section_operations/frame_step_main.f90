program main
  use frames
  implicit none
  integer, parameter :: n = 3
  type(frame) :: d, e
  type(cell) :: cells(1)
  real(8) :: u(6,n,n)
  integer :: i

  allocate(d%u(-1:4,n,n), d%v(0:5,n,n), d%in%u(2:7,n,n), d%k(n,n,1))
  d%u = reshape([(real(i, 8), i = 1, size(d%u))], shape(d%u))
  d%v = 100 + d%u
  d%in%u = 200 + d%u
  u = 300 + d%u
  d%k = 1
  d%k(3,3,1) = 2
  d%scale = 0.5d0

  call step(d, e, cells, u, n)
  print *, d%u
  print *, d%v
  print *, d%in%u
  print *, u
end program main
