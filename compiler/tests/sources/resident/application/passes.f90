module passes
implicit none
real(8), allocatable :: w(:)
contains
subroutine step(a, n, s)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
real(8), intent(out) :: s
integer :: i
call relax(a)
call smooth(a, n)
call around(a, n)
s = 0
do i = 1, size(a)
s = 0.5d0 * s + at(i, a)
enddo
end subroutine
subroutine smooth(a, n)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
integer :: d, i
do d = 1, n
do i = 2, size(a)
a(i) = a(i) + a(i-1)
enddo
a(1) = a(size(a))
enddo
end subroutine
subroutine around(a, n)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
integer :: d
do d = 1, n
a(1) = a(size(a))
call relax(a)
enddo
end subroutine
real(8) function at(i, a)
integer, intent(in) :: i
real(8), contiguous, intent(in) :: a(:)
at = a(i) * w(i)
end function
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + w(i)
enddo
end subroutine
end module
