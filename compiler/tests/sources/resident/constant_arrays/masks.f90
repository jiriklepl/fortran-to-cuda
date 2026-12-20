module masks
implicit none
contains
subroutine smooth(u, t, n, m, open)
integer, intent(in) :: n, m
logical, intent(in) :: open
real(8), intent(inout) :: u(0:m, n)
real(8), intent(in) :: t(0:m, n)
integer :: i, j
integer, allocatable :: use(:, :), act(:, :)
logical, allocatable :: on(:)
allocate(use(0:m, 1:n))
allocate(act(0:m, 1:n))
allocate(on(n))
do j = 1, n
  on(j) = .true.
  do i = 0, m
    use(i, j) = merge(1, 0, .TRUE.)
  end do
end do
do j = 1, n
  do i = 0, m
    act(i, j) = merge(1, 0, t(i, j) > 0)
  end do
end do
if (.not. open) then
  do j = 1, n
    act(0, j) = 0
  end do
end if
do j = 1, n
  do i = 1, m
    if (use(i - 1, j) /= 0 .and. act(i - 1, j) /= 0 .and. on(j)) u(i, j) = u(i, j) + t(i - 1, j)
  end do
end do
deallocate(use)
deallocate(act)
deallocate(on)
end subroutine
end module
