module work
  implicit none
  integer, allocatable :: a(:)
contains
  subroutine reset(x)
    integer, allocatable, intent(out) :: x(:)
    print *, allocated(x)
  end subroutine
  subroutine forward(callback)
    procedure(reset) :: callback
    call callback(a)
  end subroutine
  subroutine step()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call stage(reset)
  contains
    subroutine stage(f)
      procedure(reset) :: f
      call f(a)
      call forward(f)
    end subroutine
  end subroutine
  subroutine other()
    call step()
  end subroutine
end module
