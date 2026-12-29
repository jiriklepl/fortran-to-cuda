module frames
  implicit none
  type frame
    real(8), allocatable :: s(:,:)
  end type
  type, extends(frame) :: ext
  end type
  type container
    type(frame) :: d, g(2)
    type(frame), allocatable :: al
  end type
  type(container), target :: b(2), c
  type(ext), target :: e(2)
  type(frame), target :: g(2), d, other
  type(frame), allocatable :: al
  type(frame), pointer :: p => null()
contains
  subroutine fill_plain(x, n)
    integer :: n, i
    real(8) :: x(:,:)
    do i = 1, n
      x(i,1) = 2
    end do
  end subroutine
  subroutine increment(x, n)
    integer :: n, i
    real(8) :: x(:,:)
    do i = 1, n
      x(i,1) = x(i,1) + 1
    end do
  end subroutine
  subroutine run()
    integer :: k
    call fill_plain(d%s, 64)
    print *, int(d%s(1,1))
    call fill_plain(al%s, 64)
    print *, int(al%s(1,1))
    call fill_plain(p%s, 64)
    print *, int(p%s(1,1))
    call fill_plain(g(2)%s, 64)
    print *, int(other%s(1,1))
    print *, int(g(2)%s(1,1))
    k = 1
    g(k)%s(1,1) = -5
    call fill_plain(g(k)%s, 64)
    print *, int(g(k)%s(1,1))
    k = 2
    g(k)%s(1,1) = 7
    call increment(g(k)%s, 64)
    print *, int(g(2)%s(1,1))
  end subroutine
end module
