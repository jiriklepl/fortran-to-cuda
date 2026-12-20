program two_tables
use walls
implicit none
type(point), allocatable :: a(:), b(:)
integer :: i
allocate(a(3), b(3), u(6), w(3))
u = [(1.0d0 * i, i = 1, 6)]
do i = 1, 3
  a(i)%n = 1
  b(i)%n = 1
  allocate(a(i)%ip(1), b(i)%ip(1))
  a(i)%ip(1) = stencil_point(i, 1.0d0)
  b(i)%ip(1) = stencil_point(i + 3, 2.0d0)
end do
!$fort enter
call interpolate(a)
!$fort observe(w)
print '(3f8.2)', w
call interpolate(b)
!$fort leave
print '(3f8.2)', w
!$fort close
end program
