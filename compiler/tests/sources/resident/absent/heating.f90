program heating
use heat
implicit none
real(8), allocatable :: u(:,:), w(:,:), t(:,:)
integer :: i, j, n, step_number
character(8) :: mode
call get_command_argument(1, mode)
n = 24
allocate(u(n,n), w(n,n))
warm = mode == 'warm'
if (warm) then
allocate(t(n,n), extra(n,n), absent(n,n))
t = 1
extra = 0.125d0
absent = 0.25d0
else
allocate(t(0,0), extra(0,0))
end if
do j = 1, n
do i = 1, n
u(i,j) = 0.125d0 * mod(i + 3 * j, 7)
end do
end do
w = 0
!$fort enter
do step_number = 1, 5
call step(u, t, w)
end do
!$fort leave
print '(a,1x,f0.12)', 'sum', sum(u)
!$fort close
end program
