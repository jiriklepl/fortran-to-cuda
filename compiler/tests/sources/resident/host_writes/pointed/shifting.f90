program shifting
use walls
implicit none
integer :: k, n
n = 1000000
allocate(xis(n), v(2 * n + 8), lefts(n))
xis = [(2 * k, k = 1, n)]
lefts = [(2 * k + 1, k = 1, n)]
v = 0
lp => lefts
!$fort enter
call shift()
call fill()
call shift()
call fill()
!$fort leave
print '(a, i0)', 'sum: ', nint(sum(v), 8)
!$fort close
end program
