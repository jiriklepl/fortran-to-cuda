module cbs
  implicit none
  integer, allocatable :: a(:)
end module
module data_mod
  use cbs
  type token
    integer :: id = 1
  contains
    final :: cleanup
  end type
contains
  subroutine cleanup(x)
    type(token) :: x
    a(1) = a(1) + x%id
  end subroutine
end module
module work
  use cbs, only: a
  implicit none
  interface
    subroutine register(p)
      procedure() :: p
    end subroutine
  end interface
contains
  subroutine touch()
    use data_mod, only: token
    type(token) :: obj
    print *, a(1)
  end subroutine
  subroutine advance()
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
  end subroutine
  subroutine step()
    real(8), allocatable :: old(:,:,:)
    integer :: i, j, k, n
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
    call register(touch)
    call finish()
    print '(i0)', int(old(1,1,1))
    deallocate(old)
    call touch()
  end subroutine
end module
