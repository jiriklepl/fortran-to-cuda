program strided
  use work
  implicit none
  real(8) :: a(12,12)
  allocate(shared(-1:4,-1:10))
  a = 1
  call middle(a(::2,:))
  print *, int(a(1,1))
end program
