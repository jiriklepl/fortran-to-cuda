module sizes
  integer, parameter :: n = 3
end module
module left
  use right
  use sizes
end module
module right
  use left
end module
