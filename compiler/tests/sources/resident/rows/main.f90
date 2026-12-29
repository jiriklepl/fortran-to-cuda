program main
  use rows
  implicit none
  integer n, x(0:5,5,5)
  do n = 1, 5
    x = -1
    !$fort enter
    call fill(x,n)
    !$fort leave
    print *, x
  end do
end program
