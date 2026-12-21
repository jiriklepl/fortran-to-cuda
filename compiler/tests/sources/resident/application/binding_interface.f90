module counters
  implicit none
  type counter
  contains
    procedure, pass(self) :: update => increment
  end type
  interface
    integer function increment(values, self, amount)
      import counter
      integer, intent(inout) :: values
      class(counter), intent(in) :: self
      integer, intent(in) :: amount
    end function
  end interface
  type other
  contains
    procedure, nopass :: update => reset
  end type
  type observer
  contains
    procedure :: update => record
  end type
  integer :: recorded, x, n
contains
  subroutine advance(c)
    type(counter) :: c
    integer :: result
    result = c%update(Amount=n, Values=x)
  end subroutine
  subroutine clear(c)
    type(other) :: c
    integer :: result
    result = c%update(amount=n, dest=x)
  end subroutine
  integer function reset(dest, amount)
    integer, intent(out) :: dest
    integer, intent(in) :: amount
    dest = 0
    reset = amount
  end function
  integer function record(dest, amount, values)
    class(observer), intent(in) :: dest
    integer, intent(in) :: values, amount
    recorded = values
    record = amount
  end function
end module

integer function increment(dest, obj, amount)
  use counters, only: counter
  integer, intent(inout) :: dest
  class(counter), intent(in) :: obj
  integer, intent(in) :: amount
  dest = dest + amount
  increment = dest
end function
