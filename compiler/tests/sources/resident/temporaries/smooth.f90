module smooth
integer :: n
contains
subroutine twice(a)
real(8), contiguous, intent(inout) :: a(:,:,:)
real(8), allocatable :: old(:,:,:)
integer :: i, j, k
allocate(old(0:n+1, n, n))
do k = 1, n
do j = 1, n
do i = 0, n+1
old(i,j,k) = a(i+1,j,k)
enddo
enddo
enddo
do k = 1, n
do j = 1, n
do i = 1, n
a(i+1,j,k) = 0.5d0 * (old(i-1,j,k) + old(i+1,j,k))
enddo
enddo
enddo

deallocate(old)
end subroutine
end module
