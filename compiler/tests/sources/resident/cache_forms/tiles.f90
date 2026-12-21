module tiles
implicit none
integer :: strip = 5
contains
subroutine diff(v, u, n)
integer, intent(in) :: n
real(8), intent(in) :: u(-1:n+2)
real(8), intent(inout) :: v(n)
real(8) :: line(0:strip+1), wide(-1:strip+2), sq
integer :: bi, i, li
!$omp parallel private(bi, i, li, sq, line, wide)
!$omp do schedule(runtime)
do bi = 1, n, strip
  do i = bi - 1, min(bi + strip - 1, n) + 1
    li = i - bi + 1
    sq = u(i) * u(i)
    line(li) = sq + 1
  end do
  do i = bi, min(bi + strip - 1, n)
    li = i - bi + 1
    if (u(i) > 0) then
      v(i) = v(i) + line(li + 1) - line(li - 1)
    end if
  end do
end do
!$omp end do
!$omp do
do bi = 1, n, strip
  do i = bi - 2, min(bi + strip, n) + 1
    li = i - bi + 1
    wide(li) = u(i) + 0.5d0
  end do
  do i = bi, min(bi + strip - 1, n)
    li = i - bi + 1
    v(i) = v(i) * wide(li + 1) - wide(li - 2)
  end do
end do
!$omp end do
!$omp end parallel
end subroutine
end module
