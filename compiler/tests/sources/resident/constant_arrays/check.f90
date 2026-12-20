program check
use masks, only: smooth
use folded, only: smooth_folded => smooth
implicit none
integer, parameter :: n = 7, m = 9
real(8) :: u(0:m, n), v(0:m, n), t(0:m, n)
integer :: pass
call random_number(t)
t = t - 0.3d0
do pass = 1, 2
  call random_number(u)
  v = u
  call smooth(u, t, n, m, pass == 1)
  call smooth_folded(v, t, n, m, pass == 1)
  if (any(u /= v)) error stop 'differs'
end do
print *, 'same'
end program
