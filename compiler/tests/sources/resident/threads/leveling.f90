! Prints how many elements of a field three assignments in an epoch and threads after it left wrong.
program main
use columns
implicit none
integer, parameter :: n = 500, m = 400
type(field) :: x
integer :: call
allocate(x%a(n,m))
!$fort enter
do call = 1, 3
  x = 1d0*call
end do
!$fort leave
call raise(x%a, m, n)
print '(i0)', count(x%a /= 9)
!$fort close
end program
