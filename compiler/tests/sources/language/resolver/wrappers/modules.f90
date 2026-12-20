module flags
  use ieee_exceptions, only: read_flags => ieee_get_status, ieee_status_type
end module
module vendor
  use lib
end module
module wrapper
  use vendor
end module
module outer
  use wrapper, only: observe => read_flags
end module
module also
  use flags
end module
module both
  use flags, only: read_flags
  use also, only: read_flags
end module
module diamond
  use both
end module
