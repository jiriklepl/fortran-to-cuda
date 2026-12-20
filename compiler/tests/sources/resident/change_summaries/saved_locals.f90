program check
  integer :: i
  i = 1
end program
subroutine run()
  integer :: state, k
  data state /1/
  k = 1
  state = state + k
end subroutine
