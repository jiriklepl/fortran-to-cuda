module shapes
  implicit none
  integer :: grown = 0, shrunk = 0
  type :: shape
    integer :: n = 0
  contains
    procedure :: grow
    procedure, nopass :: count => count_shapes
  end type
  type, extends(shape) :: square
  contains
    procedure :: grow => grow_square
  end type
  type(square), target :: board
contains
  subroutine grow(self, by)
    class(shape), intent(inout) :: self
    integer, intent(in) :: by
    self%n = self%n + by
    grown = grown + 1
  end subroutine
  subroutine grow_square(self, by)
    class(square), intent(inout) :: self
    integer, intent(in) :: by
    self%n = self%n + 2 * by
    shrunk = shrunk + 1
  end subroutine
  integer function count_shapes()
    count_shapes = grown
  end function
end module
