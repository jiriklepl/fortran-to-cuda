module flags
  use ieee_exceptions, only: read_flags => ieee_get_status, ieee_status_type
end module
module also
  use flags
end module
module both
  use flags, only: read_flags
  use also, only: read_flags
end module
module host
  use flags
  use both
contains
  subroutine step()
    type(ieee_status_type) :: flags_now
    call read_flags(flags_now)
  end subroutine
end module
