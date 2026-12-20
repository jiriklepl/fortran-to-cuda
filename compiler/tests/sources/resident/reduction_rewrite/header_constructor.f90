module m
contains
real function f() result(r)
real :: s(2)
integer i
r = 1.0
s = 0.0
do i = 1, 10
  s = s + [r, r]
end do
r = sum(s)
end function
end module
