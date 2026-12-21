module work
  implicit none
  interface
    subroutine put(dest) bind(c)
      use iso_c_binding
      integer(c_int), intent(out) :: dest(*)
    end subroutine
  end interface
  type box
  contains
    procedure, nopass :: update => get
  end type
  type other
  contains
    procedure, nopass :: update => put
  end type
contains
  subroutine get(values)
    integer, intent(in) :: values(:)
    print *, values(1)
  end subroutine
  subroutine step(b, a)
    type(box) :: b
    integer, contiguous :: a(:)
    call b%update(values=a)
    call b%update(a)
  end subroutine
end module
