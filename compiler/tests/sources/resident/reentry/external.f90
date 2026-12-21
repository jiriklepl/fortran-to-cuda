module work
  implicit none
  integer, allocatable :: a(:)
contains
  subroutine advance()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
  end subroutine
  integer function touch()
    touch = a(1)
  end function
  subroutine apply(f)
    procedure(touch) :: f
    integer k
    k = f()
    print '(i0)', k
  end subroutine
  subroutine step(k)
    integer, intent(in) :: k
    procedure(apply), pointer :: p
    integer, external :: other
    call advance()
    call apply(touch)
    p => apply
    call p(other)
  end subroutine
end module
integer function other()
  use work, only: advance, a
  call advance()
  other = a(1)
end function
