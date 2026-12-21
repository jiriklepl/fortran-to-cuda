program bits
implicit none
integer :: i, p, status
real(4) :: x
real(8) :: y
do
  read(*, *, iostat=status) i, p
  if (status /= 0) exit
  print '(i0,7(1x,i0))', merge(1, 0, btest(i, p)), ibset(i, p), ibclr(i, p), ishft(i, p), iand(i, p), ior(i, p), &
    ieor(i, p), not(i)
end do
x = 3e20
y = 3d300
print '(es16.9e2,1x,es24.17e3)', hypot(x, 4 * x / 3), hypot(y, 4 * y / 3)
end program
