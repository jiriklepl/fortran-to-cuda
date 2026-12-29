module work
  implicit none
contains
  subroutine triple(a, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    do i = 1, n
      a(i) = 3 * a(i)
    end do
  end subroutine

  subroutine plain(a, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    if (n > 3) goto 10
    a(1) = 2
    10 do i = 1, n
      a(i) = a(i) + 1
    end do
  end subroutine

  subroutine control(a, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i
    if (n > 3) goto 10
    a(1) = 2
    10 continue
    do i = 1, n
      a(i) = a(i) + 1
    end do
  end subroutine

  subroutine adjacent(a, n, jump, again)
    integer, intent(in) :: n
    logical, intent(in) :: jump, again
    real(8), contiguous, intent(inout) :: a(:)
    integer :: i, pass
    pass = 1
    if (jump) goto 20
    do i = 1, n
      a(i) = 2 * a(i)
    end do
    20 do i = 1, n
      a(i) = a(i) + 1
    end do
    if (again .and. pass == 1) then
      pass = 2
      goto 20
    end if
  end subroutine
end module
