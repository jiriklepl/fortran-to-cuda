module m
  implicit none
  type frame
    real(8), allocatable :: s(:,:)
  end type
  type, extends(frame) :: sframe
    integer :: q = 0
  end type
contains
  subroutine step(a, d, n, total, action)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:,:)
    class(sframe), intent(inout) :: d
    real(8), intent(out) :: total
    character(*), intent(in) :: action
    type(frame) :: o
    integer :: i, j
    do j = 1, n
      do i = 1, n
        d%s(i,j) = a(i,j) + 1
      end do
    end do
    select case (action)
    case ('parent')
      total = d%frame%s(1,1) + d%frame%s(n,n)
    case ('direct')
      total = d%s(1,1) + d%s(n,n)
    case ('associate')
      associate (f => d%frame)
        total = f%s(1,1)
      end associate
    case ('write', 'replace')
      if (action == 'write') then
        d%frame%s(1,1) = 7
      else
        o%s = a + 6
        d%frame = o
      end if
      do j = 1, n
        do i = 1, n
          d%s(i,j) = d%s(i,j) * 2
        end do
      end do
      total = d%s(1,1)
    end select
  end subroutine
end module
