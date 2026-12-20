program drive
  implicit none
  real(8) :: a(10), total
  integer :: i
  a = 1
  total = 0
  !$fort reduction(+: total)
  do i = 1, 10
    total = total + a(i)
  end do
  print *, total
contains
  subroutine inside()
    do i = 1, 10
      total = max(total, a(i))
    end do
  end subroutine
end program
subroutine apart(a, n, top)
  integer, intent(in) :: n
  real(8), intent(in) :: a(n)
  real(8), intent(inout) :: top
  integer :: i
  do i = 1, n
    top = max(top, a(i))
  end do
end subroutine
