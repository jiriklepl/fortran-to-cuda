program main
  use m
  implicit none
  integer, parameter :: n = 5
  real(8) :: u(n,n,n), v(n,n,n), w(n,n,n), work(n,n,n), su, sv, sw, s
  u = 2
  v = 3
  w = 4
  v(1,1,1) = 11
  su = 0
  sv = 0
  sw = 0
  !$fort enter
  call sweep(n,4,u,v,w,work,su,sv,sw,s)
  !$fort leave
  print *, su, sv, sw, s
  print *, u, v, w
end program
