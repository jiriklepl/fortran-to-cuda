module sorting
  use iso_c_binding
  implicit none
  integer :: compared = 0
  integer, target :: keys(4) = 0
  integer :: size = 4, mode = 1
  interface
    subroutine qsort(base, n, width, compare) bind(c, name='qsort')
      import :: c_ptr, c_size_t, c_funptr
      type(c_ptr), value :: base
      integer(c_size_t), value :: n, width
      type(c_funptr), value :: compare
    end subroutine
    subroutine c_fill(n, values) bind(c)
      import :: c_int
      integer(c_int), intent(in) :: n
      integer(c_int) :: values(*)
    end subroutine
  end interface
contains
  integer(c_int) function compare(a, b) bind(c)
    integer(c_int), intent(in) :: a, b
    compared = compared + 1
    compare = a - b
  end function
  subroutine sort()
    call qsort(c_loc(keys), 4_c_size_t, 4_c_size_t, c_funloc(compare))
  end subroutine
  subroutine fill()
    call c_fill(size, keys)
  end subroutine
end module
