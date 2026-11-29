! A stand-in for the module SConstruct generates with build_info.py: ELMM's main prints it at start-up.
module BuildInfo
  implicit none
contains
  subroutine PrintBuildInfo(unit)
    integer, intent(in) :: unit
    write(unit, '(a)') 'elmm-build: resident benchmark build (no build information)'
  end subroutine
end module BuildInfo
