module other
contains
subroutine add(x, delta)
  real :: x
  real, optional :: delta
  x = x + 1
end subroutine
end module
