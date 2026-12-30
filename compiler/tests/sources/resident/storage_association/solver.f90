! `run` names its own storage in several ways while Entries keep it.
module solver
  implicit none
contains
  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 + i
    end do
  end subroutine

  subroutine double_values(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = x(i) * 2
    end do
  end subroutine

  subroutine run()
    real(8), save :: shared(64), same(64), fifth
    complex(8), save :: pairs(32)
    equivalence (shared, same), (same(5), fifth), (shared, pairs)
    integer :: i
    shared = -5
    call fill(shared, 64)
    print *, int(same(5)), int(real(pairs(3)))
    fifth = 10
    call double_values(same, 64)
    print *, int(shared(5)), int(shared(64))
    do i = 1, 64
      shared(i) = same(65 - i) + 1
    end do
    print *, int(shared(1)), int(shared(64))
  end subroutine
end module
