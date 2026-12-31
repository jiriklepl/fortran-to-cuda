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
