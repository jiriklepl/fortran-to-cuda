module settings
  implicit none
  integer :: mode = 1
end module
module config
  use settings, only: mode
  implicit none
  namelist /cfg/ mode
contains
  subroutine bump()
    mode = 2
  end subroutine
end module
module reader
  implicit none
contains
  subroutine read_mode(u)
    use settings, only: mode
    integer, intent(in) :: u
    namelist /own/ mode
    read(u, nml=own)
  end subroutine
end module
module implicit
  namelist /grp/ k
contains
  subroutine set_k()
    k = 2
  end subroutine
  subroutine read_j(u)
    integer, intent(in) :: u
    namelist /local/ j
    read(u, nml=local)
  end subroutine
end module
