program check
use tiles, only: diff, strip
use joined, only: diff_joined => diff, strip_joined => strip
implicit none
integer, parameter :: n = 23
real(8) :: u(-1:n+2), v(n), w(n)
integer :: width
call random_number(u)
u = u - 0.3d0
do width = -1, 9
  if (width == 0) cycle
  strip = width
  strip_joined = width
  call random_number(v)
  w = v
  call diff(v, u, n)
  call diff_joined(w, u, n)
  if (any(v /= w)) error stop 'differs'
end do
print *, 'same'
end program
