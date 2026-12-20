program advecting
use transport
implicit none
integer, parameter :: n = 40, m = 12
real(8), allocatable :: s(:,:), s2(:,:), u(:,:), dz(:)
integer :: i, k, step
allocate(s(-1:n+2, -1:m+2), s2(-1:n+2, -1:m+2), u(-1:n+2, -1:m+2), dz(0:m+1), open_face(0:n, m))
do k = -1, m + 2
do i = -1, n + 2
s(i,k) = sin(0.4d0 * i) + 0.1d0 * k
u(i,k) = cos(0.3d0 * i + 0.2d0 * k)
end do
end do
do k = 0, m + 1
dz(k) = 1 + 0.05d0 * k
end do
do k = 1, m
do i = 0, n
open_face(i,k) = mod(i + 3 * k, 5) /= 0
end do
end do
s2 = 0
!$fort enter
do step = 1, 3
call advect(s2, s, u, dz)
call take(s, s2)
end do
!$fort leave
print '(es24.16)', sum(s2), sum(s * s), s2(7, 5), slope(3, 4)
!$fort close
end program
