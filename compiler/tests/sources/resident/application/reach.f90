module reach
contains
subroutine scale(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 2 * a(i)
enddo
end subroutine
subroutine helper(a, k)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: k
a(k) = 0
call scale(a)
end subroutine
subroutine outer(a, steps)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: steps
integer :: i
do i = 1, steps
call helper(a, i)
enddo
end subroutine
subroutine twice(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, 2
call scale(a)
enddo
end subroutine
subroutine both(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, 2
call scale(a)
call scale(b)
enddo
end subroutine
end module
