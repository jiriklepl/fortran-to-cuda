module tiled
implicit none
integer :: tn = 8
contains
subroutine differences(u, du, n)
integer, intent(in) :: n
real(8), contiguous, intent(in) :: u(0:,0:)
real(8), contiguous, intent(inout) :: du(:,:)
integer :: i, j, bi, bj
do bj = 1, n, tn
do bi = 1, n, tn
do j = bj, min(bj+tn-1, n)
do i = bi, min(bi+tn-1, n)
du(i,j) = u(i+1,j) - u(i-1,j) + u(i,j+1)
end do
end do
end do
end do
end subroutine
end module
