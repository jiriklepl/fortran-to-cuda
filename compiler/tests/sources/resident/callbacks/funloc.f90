module work
  use iso_c_binding
  implicit none
  integer, allocatable :: a(:)
  interface
    subroutine register(p) bind(c, name="save_callback")
      use iso_c_binding
      type(c_funptr), value :: p
    end subroutine
    subroutine finish() bind(c)
    end subroutine
  end interface
contains
  subroutine touch() bind(c)
    a(1) = a(1) + 1
  end subroutine
  subroutine step()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call register(c_funloc(touch))
    call finish()
  end subroutine
end module
