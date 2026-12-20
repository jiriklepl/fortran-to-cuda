module sgs
implicit none
integer :: tn = 8
contains
subroutine model(u, nu, n)
integer, intent(in) :: n
real(8), contiguous, intent(in) :: u(0:,0:)
real(8), contiguous, intent(inout) :: nu(:,:)
real(8) :: a(2,2), b(2,2), aa
integer :: i, j, bi, bj, ii, jj
!$omp parallel do private(a,b,aa,i,j,bi,bj,ii,jj) collapse(2)
do bj = 1, n, tn
do bi = 1, n, tn
do j = bj, min(bj+tn-1, n)
do i = bi, min(bi+tn-1, n)
a(1,1) = u(i+1,j) - u(i-1,j)
a(2,1) = u(i,j+1) - u(i,j-1)
a(1,2) = u(i+1,j+1) - u(i,j)
a(2,2) = u(i,j) - u(i-1,j-1)
do jj = 1, 2
  do ii = 1, 2
    b(ii,jj) = a(1,ii) * a(1,jj) + a(2,ii) * a(2,jj)
  end do
end do
aa = 0
do jj = 1, 2
  do ii = 1, 2
    aa = aa + a(ii,jj)**2
  end do
end do
nu(i,j) = sqrt(max(b(1,1) * b(2,2) - b(1,2)**2, 0d0) / max(aa, 1d-30))
end do
end do
end do
end do
!$omp end parallel do
end subroutine
end module
