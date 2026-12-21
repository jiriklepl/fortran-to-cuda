program handing
use walls
implicit none
integer :: k, n
n = 1000000
allocate(points(n), v(2 * n + 16))
points = [(point(2 * k, 2 * k + 1), k = 1, n)]
v = [(dble(k), k = 1, 2 * n + 16)]
!$fort enter
call shift(points)
call fill()
call shift(points)
call fill()
!$fort leave
print '(a, i0)', 'sum: ', nint(sum(v), 8)
!$fort close
end program
