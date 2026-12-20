module m
contains
real function f(a) result(r)
real :: a(10)
integer i
r = 0.0
!$fort reduction(+: r)
do i = 1, 10
  a(i) = 2.
  r = r + i
end do
end function
end module
