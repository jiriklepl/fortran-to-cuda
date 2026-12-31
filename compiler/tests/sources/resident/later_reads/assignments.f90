! An assignment of a count to an INTEGER adds to it, and an element of ``base``.
module counts
  implicit none
  type count
    integer :: value = 0
  end type
  integer :: base(5) = 0
  interface assignment(=)
    module procedure add_count
  end interface
  interface pick
    module procedure pick_none
  end interface
contains
  subroutine add_count(total, added)
    integer, intent(inout) :: total
    type(count), intent(in) :: added
    total = total + added%value + base(2)
  end subroutine

  type(count) function pick_none(asked)
    logical, intent(in) :: asked
    if (asked) pick_none%value = 0
  end function
end module

! Other routines of the names ``pick`` and ``set_value``.
module numbers
  implicit none
  interface pick
    module procedure pick_number
  end interface
contains
  integer function pick_number(given)
    integer, intent(in) :: given
    pick_number = given
  end function

  subroutine set_value(value)
    integer, intent(inout) :: value
    if (value < 0) value = 3
  end subroutine
end module

! No assignment to an INTEGER scalar calls one of these.
module points
  implicit none
  type point
    integer :: place = 0
  end type
  interface assignment(=)
    module procedure put_place, get_places
  end interface
contains
  elemental subroutine put_place(left, right)
    type(point), intent(out) :: left
    integer, intent(in) :: right
    left%place = right
  end subroutine

  subroutine get_places(left, right)
    integer, intent(out) :: left(2)
    type(point), intent(in) :: right
    left = right%place
  end subroutine

  integer function give_three()
    give_three = 3
  end function
end module
