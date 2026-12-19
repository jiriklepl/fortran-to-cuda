program main
  use Tiny
  implicit none
  real :: a(8)

  a = 1
  call scale(a, size(a))
  print *, sum(a)
end program main
