module grads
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
