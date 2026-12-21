module sweeps
implicit none
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
call clear(a(1:2), 0.5d0)
call relax(a)
call clear(a(:), 1.5d0)
call relax(a)
end subroutine
subroutine clear(part, by)
real(8), intent(inout) :: part(:)
real(8), intent(in) :: by
part(1) = part(1) * by
part(size(part)) = part(size(part)) + by
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + 0.25d0 * (a(1) + a(size(a)))
enddo
end subroutine
end module
