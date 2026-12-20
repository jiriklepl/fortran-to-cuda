module settings
  implicit none
  integer :: mode = 1
end module
module config
  use settings, only: mode
  implicit none
  namelist /cfg/ mode
contains
  subroutine read_config(u)
    integer, intent(in) :: u
    read(u, nml=cfg)
  end subroutine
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
module stepping
  implicit none
contains
  subroutine step(v)
    use outside
    use settings, only: mode
    integer, intent(out) :: v
    if (mode == 1) then
      v = 1
    else
      v = 2
    end if
  end subroutine
end module
module grid
  implicit none
  type field
    real :: a(3) = 0
  end type
  type(field) :: f
  real :: w(3) = 0
end module
module user
  implicit none
contains
  subroutine total(v)
    use mpi
    use grid
    real, intent(out) :: v
    v = f%a(1) + w(1)
  end subroutine
end module
