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
  subroutine touch()
    a(1) = a(1) + 1
  end subroutine
  subroutine other()
    call advance()
    print '(i0)', a(1)
  end subroutine
  subroutine apply(f)
    procedure(touch) :: f
    call f()
  end subroutine
  subroutine step(k)
    integer, intent(in) :: k
    procedure(apply), pointer :: p
    call advance()
    call apply(touch)
    p => apply
    call p(other)
  end subroutine
end module
