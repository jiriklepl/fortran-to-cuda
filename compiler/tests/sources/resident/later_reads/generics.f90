! ``put`` doubles an INTEGER.
module doubling
  implicit none
  interface put
    module procedure put_integer
  end interface
contains
  subroutine put_integer(value)
    integer, intent(inout) :: value
    value = 2 * value
  end subroutine
end module

! ``put`` sets a LOGICAL.
module flags
  implicit none
  interface put
    module procedure put_logical
  end interface
contains
  subroutine put_logical(value)
    logical, intent(out) :: value
    value = .true.
  end subroutine

  subroutine put_three(value)
    integer, intent(out) :: value
    value = 3
  end subroutine
end module

! ``fetch`` takes one argument.
module ones
  implicit none
  interface fetch
    module procedure fetch_one
  end interface
contains
  subroutine fetch_one(value)
    integer, intent(out) :: value
    value = 1
  end subroutine
end module

! ``fetch`` takes a LOGICAL and has keywords of its own.
module switches
  implicit none
  interface fetch
    module procedure fetch_switch
  end interface
contains
  subroutine fetch_switch(switch, number)
    logical, intent(in) :: switch
    integer, intent(out) :: number
    number = merge(1, 0, switch)
  end subroutine
end module
