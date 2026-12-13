"""
Procedures of a nest that are handed arrays declared with their own lower
bounds: the sources of their tests.
"""

# The sum over a line calls a function at every point, which hands its array on
# to a procedure that reads it.
# Both declare the array from -1; the nest has an array of the same name that
# starts at 3, and hands them another one.
GRADS = """module grads
implicit none
contains
pure subroutine gradient(i, j, u, g)
integer, intent(in) :: i, j
real(8), contiguous, intent(in) :: u(-1:,-1:)
real(8), intent(out) :: g(2)
g(1) = u(i+1,j) - u(i-1,j)
g(2) = u(i,j+1) - u(i,j-1)
end subroutine
pure function dissipation(i, j, u) result(res)
integer, intent(in) :: i, j
real(8), dimension(-1:,-1:), contiguous, intent(in) :: u
real(8) :: res, g(2)
call gradient(i, j, u, g)
res = g(1)**2 + g(2)**2 + u(i,j)
end function
subroutine sums(u, w, total, n)
integer, intent(in) :: n
real(8), contiguous, intent(in) :: u(3:,3:), w(-1:,-1:)
real(8), contiguous, intent(inout) :: total(:)
real(8) :: s
integer :: i, j
do j = 1, n
s = 0
do i = 1, n
s = s + dissipation(i, j, w) + u(i+3,j+3)
end do
total(j) = s
end do
end subroutine
end module
"""

MAIN = """program graded
use grads
implicit none
integer, parameter :: n = 8
real(8) :: u(n+2,n+2), w(n+2,n+2), total(n)
integer :: i, j
do j = 1, n+2
do i = 1, n+2
u(i,j) = 0.25d0 * mod(i + 2*j, 5)
w(i,j) = 0.125d0 * mod(3*i + j, 7)
end do
end do
total = 0
!$fort enter
call sums(u, w, total, n)
!$fort leave
print '(8(1x,f0.6))', total
!$fort close
end program
"""
