module flags
  use ieee_exceptions, only: read_flags => ieee_get_status, ieee_status_type
end module
module vendor
  use lib
end module
module host
  use flags
  use vendor
contains
  subroutine step()
    type(ieee_status_type) :: flags_now
    call read_flags(flags_now)
  end subroutine
end module
