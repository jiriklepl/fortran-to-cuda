program passing
use passes
implicit none
integer :: i, n
n = 4000000
allocate(cell(n), a(n + 1), b(n), v(n))
do i = 1, n
  cell(i) = i
  v(i) = i
end do
a = 0
b = 0
!$fort enter
call twopass()
!$fort leave
print '(a, f24.1)', 'sum of b: ', sum(b)
!$fort close
end program
