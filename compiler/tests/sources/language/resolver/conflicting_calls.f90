module first
contains
  subroutine step()
  end subroutine
end module
module second
contains
  subroutine step(i)
    integer :: i
  end subroutine
end module
module host
  use first, only: step
  use second, only: step
contains
  subroutine run()
    call step()
  end subroutine
end module
