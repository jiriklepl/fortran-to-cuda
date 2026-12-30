program main
  use others, only: w
  use saves, only: v
  use work, only: step
  implicit none
  integer, parameter :: n = 64
  integer :: i
  allocate(v(n), w(n))
  v = [(i, i = 1, n)]
  w = 0
  !$fort stay
  do i = 1, 3
    call step(n)
  end do
  !$fort end stay
  !$fort close
  print '(4f12.2)', v(1), sum(v), w(1), sum(w)
end program
