module kinds
  implicit none
  type point
    real(8) :: v
  end type
end module
module tables
  use kinds, only: joint => point
  implicit none
  type container
    type(joint), allocatable :: items(:)
  end type
  type(container), target :: b(2)
end module
module frames
  use tables
  implicit none
contains
  subroutine fill_plain(x, n)
    integer :: n, i
    type(joint), target :: x(:)
    do i = 1, n
      x(i)%v = 2
    end do
  end subroutine
  subroutine run()
    integer :: k
    type(container) :: copy
    type(joint) :: one
    type(joint), allocatable :: many(:)
    allocate(b(1)%items(64))
    b(1)%items%v = -5
    call fill_plain(b(1)%items, 64)
    copy = b(1)
    print *, int(copy%items(1)%v)
    copy%items%v = 11
    call fill_plain(b(1)%items, 64)
    b(1) = copy
    print *, int(b(1)%items(1)%v)

    call fill_plain(b(1)%items, 64)
    one = b(1)%items(1)
    print *, int(one%v)
    call fill_plain(b(1)%items, 64)
    many = b(1)%items
    print *, int(many(1)%v)
    call fill_plain(b(1)%items, 64)
    many = b(1)%items(1:32)
    print *, int(many(1)%v)

    many%v = 7
    call fill_plain(b(1)%items, 64)
    b(1)%items(1:32) = many
    print *, int(b(1)%items(1)%v)
    call fill_plain(b(1)%items, 64)
    b(1)%items = many
    print *, int(b(1)%items(1)%v)
    k = 1
    associate (value => b(k)%items(1)%v)
      k = 2
      call fill_plain(b(1)%items, 32)
      print *, int(value)
      call fill_plain(b(1)%items, 32)
      value = 8
    end associate
    print *, int(b(1)%items(1)%v)
    one%v = 9
    associate (first => b(1)%items(1))
      call fill_plain(b(1)%items, 32)
      first = one
    end associate
  end subroutine
end module
