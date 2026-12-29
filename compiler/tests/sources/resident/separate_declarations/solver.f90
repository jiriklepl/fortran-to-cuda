module operations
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

end module

module solver
  use operations
  implicit none
  real(8) :: direct(64), z, scalar, shared
  dimension z(64)
  common /work/ shared(64)
  real(8), dimension(64) :: attr
  target backing(64)
  allocatable scratch(:)
  real(8) :: backing, scratch, p
  pointer p(:)
contains
  subroutine update(z)
    dimension z(64)
    real(8) :: z
    intent(inout) z
    real(8) :: total
    z = -5
    call fill(z, 64)
    total = z(1)
    z(1) = 11
    call double_values(z, 64)
    print *, int(total), int(z(1))
  end subroutine

  subroutine update_implicit(x)
    implicit real(8) (x)
    dimension x(64)
    real(8) :: total
    x = -5
    call fill(x, 64)
    total = x(1)
    x(1) = 13
    call double_values(x, 64)
    print *, int(total), int(x(1))
  end subroutine

  subroutine run()
    real(8) :: total
    block
      real(8) :: z
      z = 19
      scalar = z
    end block
    z = -5
    call fill(z, 64)
    total = z(1)
    z(1) = 7
    call double_values(z, 64)
    print *, int(total), int(z(1))
    call update(direct)
    call update_implicit(direct)
    direct = -5
    attr = -5
    shared = -5
    backing = -5
    allocate(scratch(64))
    scratch = -5
    p => backing
    call fill(direct, 64)
    call fill(attr, 64)
    call fill(scratch, 64)
    call fill(backing, 64)
    total = backing(1)
    call fill(p, 64)
    total = total + direct(1) + attr(1) + scratch(1) + p(1)
    call fill(shared, 64)
    total = total + shared(1)
    print *, int(total), int(scalar)
    deallocate(scratch)
  end subroutine
end module
