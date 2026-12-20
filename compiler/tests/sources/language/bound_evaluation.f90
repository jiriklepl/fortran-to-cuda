module bounds
implicit none
contains
subroutine ascending(a, n)
  integer, intent(inout) :: a(:)
  integer, intent(in) :: n
  integer :: i, j
  do i = 1, n
    do j = 1, 4/n
      a(j) = a(j) + i
    end do
  end do
end subroutine
subroutine descending(a, n)
  integer, intent(inout) :: a(:)
  integer, intent(in) :: n
  integer :: i, j
  do i = n, 1, -1
    do j = 1, 4/n
      a(j) = a(j) + i
    end do
  end do
end subroutine
subroutine twice(a, n)
  integer, intent(inout) :: a(:)
  integer, intent(in) :: n
  integer :: i, j
  do i = 1, n
    do j = 1, 4/n
      a(j) = a(j) + i
    end do
  end do
  do i = 1, n
    do j = 1, 4/n
      a(j) = a(j) + i
    end do
  end do
end subroutine
end module
