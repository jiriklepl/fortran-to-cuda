module planes
implicit none
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:,:)
call relax(a)
call carry(a)
end subroutine
subroutine carry(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, k
do k = 2, size(a, 2)
do i = 1, size(a, 1)
a(i,k) = a(i,k) + a(i,k-1)
enddo
enddo
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, k
do k = 1, size(a, 2)
do i = 1, size(a, 1)
a(i,k) = 0.5d0 * a(i,k)
enddo
enddo
end subroutine
end module
