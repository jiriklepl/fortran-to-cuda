program tracing
use tracers
implicit none
integer :: i, j, s, step
n = 12
count = 3
allocate(tracer(0:n+1,0:n+1,count), change(0:n+1,0:n+1,count), mean(n,n))
allocate(wall_i(n), wall_j(n), sums(n+2,n+2,count), totals(count))
tracer = 0
change = 0
mean = 0
sums = 0
totals = 0
do s = 1, count
do j = 1, n
do i = 1, n
tracer(i,j,s) = 0.125d0 * mod(i * s + 2 * j, 9)
end do
end do
end do
do i = 1, n
wall_i(i) = i
wall_j(i) = 1 + mod(5 * i, n)
end do
!$fort enter
do step = 1, 4
call advance(0.125d0)
end do
!$fort leave
print '(a,*(1x,f0.12))', 'tracers', (sum(tracer(:,:,s)), s = 1, count)
print '(a,*(1x,f0.12))', 'changes', (sum(abs(change(:,:,s))), s = 1, count)
print '(a,1x,f0.12)', 'mean', sum(mean)
print '(a,*(1x,f0.12))', 'sums', (sum(sums(:,:,s)), s = 1, count)
print '(a,*(1x,f0.12))', 'totals', totals
!$fort close
end program
