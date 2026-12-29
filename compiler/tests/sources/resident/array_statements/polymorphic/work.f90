module work
  implicit none
  type base
    integer :: x
  end type
  type, extends(base) :: child
    integer :: y
  end type
  interface assignment(=)
    module procedure assign_numbers
  end interface
contains
  subroutine assign_numbers(lhs,rhs)
    class(base), allocatable, intent(out) :: lhs(:)
    integer, intent(in) :: rhs(:)
    allocate(base :: lhs(size(rhs)))
    lhs%x = -rhs
  end subroutine
  subroutine step(w,v,c,d)
    integer :: w(:)
    real :: v(:)
    type(base) :: c(:)
    type(child) :: d(:)
    class(*), allocatable :: q(:)
    class(base), allocatable :: p(:)
    w = w + 1
    q = w
    p = c
    call show(q)
    call show(p)
    q = v
    p = d
    call show(q)
    call show(p)
    q = w(:1)
    p = c(:1)
    call show(q)
    call show(p)
    p = w
    call show(p)
  end subroutine
  subroutine show(a)
    class(*) :: a(:)
    select type(a)
    type is (integer)
      print *, 'integer', size(a), a
    type is (real)
      print *, 'real', size(a), int(a)
    type is (base)
      print *, 'base', size(a), a%x
    type is (child)
      print *, 'child', size(a), a%x, a%y
    end select
  end subroutine
end module
