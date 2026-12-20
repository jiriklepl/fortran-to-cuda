program main
use forces
implicit none
real(8) :: f(4), u(3,4)
u = reshape([1d0, 2d0, 3d0, -1d0, 2d0, 3d0, 4d0, -5d0, 6d0, 70d0, 80d0, 9d0], [3, 4])
f = 0
call force(f, u)
print '(4f12.4)', f
end program
