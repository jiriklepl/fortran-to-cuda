module work
  implicit none
  integer, allocatable :: a(:)
  type token
    integer :: id = 1
  contains
    final :: finish
  end type
contains
  subroutine finish(x)
    type(token) :: x
    a(1) = a(1) + x%id
  end subroutine
  subroutine step(k)
    integer, intent(in) :: k
    type(token) :: obj
    integer :: i
    obj%id = k
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    if (k==1) return
  end subroutine
end module
