module work
  implicit none
  integer, allocatable :: a(:)
contains
  subroutine advance()
    integer i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
  end subroutine
  subroutine step(k)
    integer, intent(in) :: k
    call advance()
    call apply(read_at)
    call advance()
  end subroutine step
  pure function read_at(i) result(value)
    integer, intent(in) :: i
    integer :: value
    value = a(i)
  end function
  integer function other(i)
    integer, intent(in) :: i
    call advance()
    other = a(i)
  end function
  subroutine apply(f)
    procedure(read_at) :: f
    integer k
    k = f(1)
    print '(i0)', k
  end subroutine
end module
