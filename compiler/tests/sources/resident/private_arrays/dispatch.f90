module expose
  integer :: calls = 0
  interface
    integer function stable(n)
      integer, intent(in) :: n
      !$omp declare variant(counting) match(implementation={vendor(gnu)})
    end function
  end interface
contains
  integer function counting(n)
    integer, intent(in) :: n
    calls = calls + 1
    counting = 1
  end function
end module

integer function stable(n)
  integer, intent(in) :: n
  stable = 1
end function
