module rows
  implicit none
  integer, parameter :: width = 8
contains
  subroutine twice(a)
    real, intent(inout) :: a(:)
    integer :: i
    do i = 1, size(a)
      a(i) = 2 * a(i)
    end do
  end subroutine twice

  subroutine sweep(u, m)
    real, intent(inout) :: u(:, :)
    integer, intent(in) :: m
    integer :: j
    real :: line(m), fixed(width)
    do j = 1, size(u, 2)  !$fort private(j, line, fixed)
      call half(u(:, j))
    end do
  contains
    subroutine half(a)
      real, intent(inout) :: a(:)
      integer :: i
      do i = 1, size(a)
        a(i) = a(i) / 2
      end do
    end subroutine half
  end subroutine sweep
end module rows
