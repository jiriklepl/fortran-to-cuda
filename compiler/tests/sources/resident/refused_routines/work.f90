! `work` runs Entries before and after it calls a refused Routine of `legacy`,
! by another route in each subroutine.
module fields
  implicit none
  real(8), allocatable, target :: a(:)
contains
  subroutine double_all()
    integer :: i
    do i = 1, size(a)
      a(i) = 2*a(i)
    end do
  end subroutine
end module

module legacy
  use fields
  implicit none
  type :: tool
  contains
    procedure, nopass :: run => jump
  end type
contains
  subroutine jump(n)
    integer, intent(in) :: n
    if (n < 0) goto 10
    a(1) = a(1) + sum(a)
10  continue
  end subroutine

  real(8) function total(n)
    integer, intent(in) :: n
    total = 0
    if (n < 0) goto 10
    total = sum(a)
10  continue
  end function

  subroutine first(n)
    integer, intent(in) :: n
    a(1) = -1
    entry second(n)
    a(2) = a(2) + n + sum(a)
  end subroutine

  subroutine renew(n)
    integer, intent(in) :: n
    real(8), allocatable :: old(:)
    if (n < 0) goto 10
    old = a
    deallocate (a)
    allocate (a(size(old)))
    a = old + 1
10  continue
  end subroutine

  subroutine launch(n)
    integer, intent(in) :: n
    if (n < 0) goto 10
    call double_all()
    a(3) = a(3) + a(1)
10  continue
  end subroutine

  subroutine halve(n)
    integer, intent(in) :: n
    real(8) :: half, x
    half(x) = x/2
    a(n) = half(a(n))
  end subroutine

  subroutine label_jump(n) bind(c, name="legacy_jump")
    integer, value :: n
    if (n < 0) goto 10
    a(4) = a(4) + sum(a)
10  continue
  end subroutine
end module

module work
  use fields
  use legacy
  implicit none
  interface
    subroutine outside(n) bind(c, name="legacy_jump")
      integer, value :: n
    end subroutine
  end interface
contains
  subroutine apply(f, n)
    interface
      subroutine f(n)
        integer, intent(in) :: n
      end subroutine
    end interface
    integer, intent(in) :: n
    call f(n)
  end subroutine

  subroutine by_name(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call jump(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine by_function(n)
    integer, intent(in) :: n
    integer :: i
    real(8) :: s
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    s = total(n)
    do i = 1, size(a)
      a(i) = a(i) + s
    end do
  end subroutine

  subroutine by_statement_function(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call halve(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine by_entry(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call second(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine by_binding(n)
    integer, intent(in) :: n
    type(tool) :: t
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call t%run(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine by_argument(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call apply(jump, n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine by_label(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call outside(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine that_frees(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call renew(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine

  subroutine that_launches(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call launch(n)
    do i = 1, size(a)
      a(i) = a(i)/2
    end do
  end subroutine
end module
