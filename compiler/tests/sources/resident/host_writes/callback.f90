program main
use work
implicit none
integer :: k, n
n = 1000
allocate(xis(n), va(2 * n + 8))
xis = [(2 * k, k = 1, n)]
va = 0
!$fort enter
call step(touch)
call step(touch)
!$fort leave
print '(a, 2f8.1)', 'va(8), va(10): ', va(8), va(10)
!$fort close
end program
