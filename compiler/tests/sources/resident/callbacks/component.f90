module work
  implicit none
  integer, allocatable :: a(:)
  type handler
    procedure(touch), pointer, nopass :: cb
  end type
  interface
    subroutine register(p)
      procedure() :: p
    end subroutine
  end interface
contains
  subroutine touch()
    a(1) = a(1) + 1
  end subroutine
  subroutine step()
    integer :: i
    type(handler) :: obj
    obj%cb => touch
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call register(obj%cb)
    call finish()
  end subroutine
end module
