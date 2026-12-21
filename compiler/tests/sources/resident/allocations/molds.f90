module molds
implicit none
real(8), allocatable :: a(:), b(:), c(:)
contains
subroutine step()
integer :: i
do i = 1, size(a)
  a(i) = 0.5d0 * a(i) + 1
end do
allocate(b, mold=a)
allocate(c, source=a)
do i = 1, size(b)
  b(i) = 2 * a(i) + c(i)
end do
end subroutine
end module
