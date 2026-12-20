module work
  implicit none
  integer, allocatable :: a(:)
  type token
    integer :: id = 1
  contains
    final :: finish
  end type
  type(token), allocatable :: box, other
contains
  subroutine finish(x)
    type(token) :: x
    call increment()
    a(1) = 10*a(1) + x%id
  end subroutine
  subroutine increment()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
  end subroutine
  subroutine step()
    integer, allocatable :: old(:,:,:)
    integer :: i
    allocate(old(size(a),1,1))
    do i = 1, size(a)
      old(i,1,1) = a(i) + 1
      a(i) = old(i,1,1)
    end do
    call move_alloc(box, other)
    if (old(1,1,1) /= 1) error stop
    deallocate(old)
  end subroutine
end module
