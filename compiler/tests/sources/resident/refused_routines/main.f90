program main
  use work
  implicit none
  integer :: i
  allocate (a(64))
  a = [(real(i, 8), i=1, 64)]
  !$fort stay
  call by_name(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_function(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_statement_function(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_entry(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_binding(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_argument(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call by_label(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call that_frees(1)
  !$fort end stay
  print '(4f20.6)', a(1:4)
  !$fort stay
  call that_launches(1)
  !$fort end stay
  print '(4f20.6)', a(1:4), sum(a)
  !$fort close
end program
