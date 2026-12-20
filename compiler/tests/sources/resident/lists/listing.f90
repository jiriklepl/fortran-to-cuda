program listing
use lists
implicit none
real(8) :: u(8, 3), total
integer :: k, n
allocate(lower(8), upper(6), inner(4), none(0))
do k = 1, 8
  lower(k)%zk = mod(k, 2)
  lower(k)%ustar = k
end do
do k = 1, 6
  upper(k)%zk = 1
  upper(k)%ustar = 10 * k
end do
do k = 1, 4
  inner(k)%zk = mod(k + 1, 2)
  inner(k)%ustar = 100 * k
end do
table(1,1)%points => lower
table(2,1)%points => upper
table(3,1)%points => inner
table(1,2)%points => upper(2:5)
table(2,2)%points => none
table(3,2)%points => lower(1:7:2)
box%points => inner
u = 0
!$fort enter
do n = 1, 3
  call step(u, 0.5d0 * n, total)
  print '(es24.16)', total
end do
!$fort leave
print '(es24.16)', sum(u), sum(lower%ustar), sum(upper%ustar), sum(inner%ustar)
!$fort close
end program
