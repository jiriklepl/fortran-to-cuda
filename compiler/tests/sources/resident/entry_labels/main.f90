program main
  use work
  implicit none
  integer, parameter :: n = 64
  real(8) :: a(n)
  character(12) :: mode
  call get_command_argument(1, mode)
  a = 1
  !$fort enter
  call triple(a, n)
  select case (mode)
  case ('plain')
    call plain(a, n)
  case ('control')
    call control(a, n)
  case default
    call adjacent(a, n, mode /= 'through', mode == 'again')
  end select
  call triple(a, n)
  !$fort leave
  print '(64i4)', int(a)
  !$fort close
end program
