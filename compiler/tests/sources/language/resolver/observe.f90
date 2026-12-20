module flags
  use lib
  use ieee_exceptions, only: ieee_get_status, ieee_status_type
end module
module host
  use flags, only: observe => ieee_get_status, ieee_status_type
contains
  subroutine step()
    type(ieee_status_type) :: flags
    call observe(flags)
  end subroutine
end module
