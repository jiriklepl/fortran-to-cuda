module boundaries
  implicit none
  abstract interface
    subroutine face(x)
      integer, contiguous, intent(inout) :: x(:)
    end subroutine
  end interface
contains
  subroutine left(x)
    integer, contiguous, intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
    end do
  end subroutine
  subroutine right(x)
    integer, contiguous, intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 2
    end do
  end subroutine
end module
module work
  use boundaries
  implicit none
  integer, allocatable :: a(:)
contains
  subroutine forward(x, callback)
    integer, contiguous, intent(inout) :: x(:)
    procedure(face) :: callback
    call callback(x)
  end subroutine
  subroutine other(x)
    integer, contiguous, intent(inout) :: x(:)
    call left(x)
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
      call boundary(a)
      call add()
      call forward(a, boundary)
    end subroutine stage
    subroutine extra()
      call left(a)
    end subroutine
  end subroutine
end module
