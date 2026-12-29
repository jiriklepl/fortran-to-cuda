module storage
  implicit none
  real(8) :: shared(64), same(64), fifth
  complex(8) :: pairs(32)
  equivalence (shared, same), (same(5), fifth), (shared, pairs)
  real(8) :: work(64)
  common /values/ work
end module

module solver
  use storage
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

  subroutine read_common(total)
    real(8), intent(out) :: total
    real(8) :: listed(64)
    common /values/ listed
    total = listed(5)
  end subroutine

  subroutine read_partition(total)
    implicit real(8) (m)
    real(8), intent(out) :: total
    real(8) :: head(4), tail(59)
    common /values/ head, middle, tail
    total = middle
  end subroutine

  subroutine run()
    real(8) :: total
    character(80) :: buffer
    namelist /view/ fifth
    shared = 0
    call fill(shared, 64)
    block
      real(8) :: same(1)
      same(1) = -99
      print *, int(same(1))
    end block
    total = same(1) + fifth
    print *, int(total)
    call fill(shared, 64)
    same(1) = 7
    call double_values(shared, 64)
    print *, int(shared(1) + shared(2))
    call fill(shared, 64)
    print *, int(real(pairs(32)) + aimag(pairs(32)))
    work = 0
    call fill(work, 64)
    call read_common(total)
    print *, int(total)
    work = 0
    call fill(work, 64)
    call read_partition(total)
    print *, int(total)
    shared = 0
    call fill(shared, 64)
    write (buffer, nml=view)
    fifth = 0
    read (buffer, nml=view)
    print *, int(fifth)
  end subroutine
end module
