module helpers
contains
subroutine show(a, n)
integer, intent(in) :: n
real(8), intent(in) :: a(n)
print *, sum(a)
end subroutine
end module
program drive
use helpers
implicit none
integer, parameter :: n = 100
real(8) :: a(n), b(n)
integer :: i, step
a = 1
b = 0
do step = 1, 3
  do i = 2, n - 1
    b(i) = 0.5d0 * (a(i-1) + a(i+1))
  end do
  call show(b, n)
  do i = 2, n - 1
    a(i) = b(i)
  end do
end do
end program
