module storage
  procedure(), pointer :: saved
end module

subroutine register(p)
  use storage
  procedure() :: p
  saved => p
  call saved()
end subroutine

subroutine finish()
  use storage
  call saved()
end subroutine
