module products
implicit none
real(8), allocatable :: a(:, :), x(:), y(:), tmp(:), r(:), s(:), q(:)
contains
subroutine atax()
integer :: i, j
do i = 1, size(y)
  y(i) = 0
end do
do i = 1, size(tmp)
  tmp(i) = 0
  do j = 1, size(y)
    tmp(i) = tmp(i) + a(j, i) * x(j)
  end do
  do j = 1, size(y)
    y(j) = y(j) + a(j, i) * tmp(i)
  end do
end do
end subroutine
subroutine bicg()
integer :: i, j
do i = 1, size(s)
  s(i) = 0
end do
do i = 1, size(q)
  q(i) = 0
  do j = 1, size(s)
    s(j) = s(j) + r(i) * a(j, i)
    q(i) = q(i) + a(j, i) * x(j)
  end do
end do
end subroutine
end module
