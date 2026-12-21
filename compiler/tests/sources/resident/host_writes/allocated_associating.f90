program associating
use m
implicit none
integer :: i
allocate(a(10), b(10))
a = [(real(i), i = 1, 10)]
b = [(real(10 * i), i = 1, 10)]
!$fort enter
call s(10)
call s(10)
!$fort leave
print '(10f8.1)', a
print '(10f8.1)', b
!$fort close
end program
