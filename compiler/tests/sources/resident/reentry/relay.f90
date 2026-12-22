module m
  implicit none
  integer, allocatable :: a(:)
  abstract interface
    subroutine tick()
    end subroutine
  end interface
contains
  subroutine step()
    call stage(bump)
  contains
    subroutine stage(f)
      procedure(tick) :: f
      call relay(f)
    end subroutine
    subroutine relay(g)
      procedure(tick) :: g
      call g()
    end subroutine
    subroutine bump()
      integer :: i
      do i = 1, size(a)
        a(i) = a(i) + 1
      end do
    end subroutine
  end subroutine
  subroutine other()
    call step()
  end subroutine
end module
