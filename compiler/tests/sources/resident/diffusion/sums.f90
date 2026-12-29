program main
use m
implicit none
real(8) a(5),s
a = [1,2,3,4,5]
s = 3
!$fort enter
call step(a,10*a,5,3,s)
!$fort leave
print *,s
end program
