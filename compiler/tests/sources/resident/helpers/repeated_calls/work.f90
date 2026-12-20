module work
use other, only: add
implicit none
type point
  real :: x
end type
type(point) :: points(10)
contains
subroutine move(p)
  type(point), intent(inout) :: p
  p%x = p%x + 1
end subroutine
subroutine scale(x, f)
  real :: x
  real, optional :: f
  x = x * 2
end subroutine
subroutine run()
  integer :: i
  do i = 1, 10
    call move(points(i))
    call scale(points(i)%x)
    call add(points(i)%x)
  end do
  do i = 1, 10
    call move(points(i))
    call add(points(i)%x)
  end do
end subroutine
end module
