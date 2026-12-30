! Run one form of actual argument three times on changing values.
program values_main
  use values
  implicit none
  real(8), allocatable :: p(:), w(:)
  character(40) :: form
  integer :: i, round
  call get_command_argument(1, form)
  allocate(p(n + 1), w(n), a(n, n))
  allocate(series :: any_point)
  select type (any_point)
  type is (series)
    any_point%w = spread([(1 + 0.5d0 * i, i = 1, n)], 2, 2)
  end select
  a = reshape([(1 + 0.01d0 * i, i = 1, n * n)], [n, n])
  !$fort enter
  do round = 1, 3
    p = 60
    w = [(round + 0.5d0 * i, i = 1, n)]
    points%x = [(round + 0.125d0 * i, i = 1, n)]
    nested%points%x = [(round + 0.25d0 * i, i = 1, n)]
    a = a + 1
    call step(trim(form), p, w, 10d0 * round)
    print '(3f12.6, f14.6)', p(1:3), sum(p)
  end do
  !$fort close
  deallocate(p, w)
end program
