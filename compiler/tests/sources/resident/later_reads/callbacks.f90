! Runs a routine that it was given earlier.
module callbacks
  implicit none
  abstract interface
    subroutine callback()
    end subroutine
  end interface
  procedure(callback), pointer :: kept => null()
contains
  subroutine keep(routine)
    procedure(callback) :: routine
    kept => routine
  end subroutine

  subroutine call_kept()
    call kept()
  end subroutine
end module
