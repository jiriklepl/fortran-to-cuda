module work
  implicit none
  integer, allocatable :: a(:)
  type handler
    procedure(touch), pointer, nopass :: cb
  end type
  interface
    subroutine register(p)
      procedure() :: p
    end subroutine
  end interface
contains
  subroutine advance()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
  end subroutine
  subroutine touch()
  end subroutine
  subroutine risky()
    !$fort leave
    call advance()
    print '(i0)', a(1)
  end subroutine
  subroutine step()
    real(8), allocatable :: old(:,:,:)
    type(handler) :: obj
    integer :: i, j, k, n
    obj%cb => touch
    call swap()
    n = 8
    allocate(old(n,n,n))
    do k = 1, n
      do j = 1, n
        do i = 1, n
          old(i,j,k) = i + j + k
        end do
      end do
    end do
    call advance()
    call register(obj%cb)
    call finish()
    print '(i0)', int(old(1,1,1))
    deallocate(old)
  contains
    subroutine swap()
      obj = handler(risky)
    end subroutine
  end subroutine
end module
