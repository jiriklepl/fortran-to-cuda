program calling_in_loop
use walls
implicit none
integer :: i, n
n = 100
allocate(cells(n), lefts(n), cnt(n), v(4 * n + 4))
do i = 1, n
  cells(i) = 4 * i - 3
  lefts(i) = 4 * i - 1
  cnt(i) = i
end do
v = [(dble(i), i = 1, 4 * n + 4)]
!$fort enter
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
!$fort close
end program
