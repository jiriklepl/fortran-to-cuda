module objects
  implicit none
  type point
    real(8) :: x, w
  end type
  type(point), allocatable :: pts(:), saved(:)
  integer, allocatable :: marks(:)
  integer :: n
contains
  logical function bump(a)
    real(8), intent(inout) :: a(:)
    !$omp single
    a(1) = a(1) + 1
    !$omp end single
    bump = a(1) > 2
  end function
  subroutine step(a, v)
    real(8), contiguous, intent(inout) :: a(:)
    real(8), optional, allocatable, intent(inout) :: v(:)
    integer :: i
    do i = 1, size(pts)
      pts(i)%x = pts(i)%x + pts(i)%w
    end do
    do i = 1, size(marks)
      marks(i) = marks(i) + 1
    end do
    do i = 1, n
      a(i) = a(i) * 2
    end do
    if (bump(a)) then
      n = n + 1
    end if
    v(1) = 0
    pts(2)%x = 0
    pts = saved
    deallocate(marks)
    do i = 1, n
      a(i) = a(i) + 1
      if (a(i) > 9) stop 'too large'
    end do
  end subroutine
end module
