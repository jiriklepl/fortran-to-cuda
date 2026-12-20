module stencil
integer :: n
contains
pure real(8) function centred(i, a, h)
integer, intent(in) :: i
real(8), contiguous, intent(in) :: a(-2:)
real(8), intent(in) :: h
centred = (a(i+1) - a(i-1)) / (2*h)
end function
pure real(8) function total(a)
real(8), contiguous, intent(in) :: a(-2:)
total = sum(a)
end function
subroutine slope(u, du, h)
real(8), contiguous, intent(in) :: u(0:)
real(8), contiguous, intent(inout) :: du(0:)
real(8), intent(in) :: h
integer :: i
do i = 1, n
du(i) = centred(i - 2, u, h)
enddo
end subroutine
subroutine scaled(u, du)
real(8), contiguous, intent(in) :: u(0:)
real(8), contiguous, intent(inout) :: du(0:)
integer :: i
do i = 1, n
du(i) = total(u)
enddo
end subroutine
end module
