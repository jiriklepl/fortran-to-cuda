module reports
use iso_c_binding
implicit none
real(8), allocatable :: a(:)
type(c_funptr) :: handler = c_null_funptr
contains
recursive subroutine report() bind(C)
print '(es25.17)', sum(a)
end subroutine
subroutine start()
handler = c_funloc(report)
end subroutine
subroutine advance()
integer :: i
do i = 1, size(a)
  a(i) = 0.5d0 * a(i) + 1
end do
call report()
end subroutine
end module
