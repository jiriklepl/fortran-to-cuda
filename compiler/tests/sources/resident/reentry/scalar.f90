module boundaries
  implicit none
  abstract interface
    subroutine face(x, n)
      integer, contiguous, intent(inout) :: x(:)
      integer, intent(in) :: n
    end subroutine
  end interface
contains
  subroutine left(x, n)
    integer, contiguous, intent(inout) :: x(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + n
    end do
  end subroutine
  subroutine right(x, n)
    integer, contiguous, intent(inout) :: x(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 2 * n
    end do
  end subroutine
end module
module work
  use boundaries
  implicit none
  integer, allocatable :: a(:)
contains
  subroutine forward(x, callback, n)
    integer, contiguous, intent(inout) :: x(:)
    procedure(face) :: callback
    integer, intent(in) :: n
    call callback(x, n)
  end subroutine
  subroutine other(x, n)
    integer, contiguous, intent(inout) :: x(:)
    integer, intent(in) :: n
    call left(x, n)
    print '(i0)', x(1)
  end subroutine
  subroutine step(k)
    integer, intent(in) :: k
    if (k == 1) then
      call stage(left, extra)
    else
      call stage(add=extra, boundary=right)
    end if
  contains
    subroutine stage(boundary, add)
      procedure(face) :: boundary
      procedure(extra) :: add
      call boundary(a, k)
      call add()
      call forward(a, boundary, k)
    end subroutine stage
    subroutine extra()
      call left(a, k)
    end subroutine
  end subroutine
end module
