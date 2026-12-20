module levels
integer :: n
contains
subroutine blend(u, to, from)
real(8), contiguous, intent(inout) :: u(0:,0:,:)
integer, intent(in) :: to, from
integer :: i, j
do j = 1, n
do i = 1, n
u(i,j,to) = 0.5d0 * u(i,j,to) + 0.125d0 * (u(i-1,j,from) + u(i+1,j,from) + u(i,j-1,from) + u(i,j+1,from))
enddo
enddo
end subroutine
subroutine double(v)
real(8), intent(inout) :: v(:)
integer :: i
do i = 1, size(v)
v(i) = 2 * v(i)
enddo
end subroutine
end module
