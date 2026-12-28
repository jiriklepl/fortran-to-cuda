module steps
implicit none
contains
subroutine step(s, n, m)
integer, intent(in) :: n, m
real(8), contiguous, intent(inout) :: s(:,:)
real(8), dimension(n) :: f
integer :: k, l
do l = 1, m
  do k = 1, n
    f(k) = 2*s(k+1,l)
  end do
  do k = 1, n
    s(k,l) = s(k,l) + f(k)
  end do
end do
end subroutine
end module
