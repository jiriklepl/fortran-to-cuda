module storage
  implicit none
  real(8) :: a(64), same(64), third, partial(63)
  equivalence (a, same), (same(3), third)
  equivalence (a(2), partial)
  real(8) :: first(64), second(64)
  common /values/ first, second
end module

module views
  implicit none
  real(8) :: head, offset(64), tail(63)
  common /values/ head, offset, tail
end module

module solver
  use storage
  use views, only: shifted => offset
  implicit none
contains
  subroutine fill(x)
    real(8), intent(out) :: x(64)
    integer :: i
    do i = 1, 64
      x(i) = 2 + i
    end do
  end subroutine

  subroutine run()
    integer :: i
    real(8), save :: v(64)

    call fill(a)
    do i = 1, 64
      a(i) = same(i) + 2
    end do
    print *, int(a(1))

    call fill(a)
    do i = 1, 64
      a(i) = same(3) + a(i)
    end do
    print *, int(a(64))

    call fill(a)
    do i = 1, 64
      a(i) = third + a(i)
    end do
    print *, int(a(64))

    call fill(a)
    do i = 1, 63
      a(i) = partial(i) + 2
    end do
    print *, int(a(1))

    second = 0
    call fill(first)
    do i = 1, 64
      first(i) = shifted(i) + 2
    end do
    print *, int(first(1)), int(first(64))

    do i = 1, 64
      second(i) = second(i) + first(i)
    end do
    print *, int(second(1))

    call fill(a)
    do i = 1, 64
      v(i) = same(i) + a(i)
    end do
    print *, int(v(1))
  end subroutine
end module
