module blocks
implicit none
real(8), allocatable :: a(:), b(:)
contains
subroutine smooth()
block
  integer :: i, n
  real(8) :: t
  do i = 2, size(a) - 1
    t = a(i - 1) + a(i + 1)
    n = 2
    b(i) = t / n
  end do
end block
end subroutine
end module
