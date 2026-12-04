! The wall clock time of the phases of a program.
!
! An application's description names the places where its phases begin (``phase`` in an edit) and the place
! where the times are printed (``report = "phases"``); the build compiles this module with the application and
! puts the calls there. A phase lasts until the next one begins or the times are printed. One that begins again,
! as in a loop, adds to its time. One thread calls these procedures.
module fort_phase_clock
  use, intrinsic :: iso_fortran_env, only: int64, real64, output_unit
  implicit none
  private
  public :: fort_phase_begin, fort_phase_report

  integer, parameter :: most = 64
  character(len=64) :: names(most)
  integer(int64) :: counts(most) = 0
  integer(int64) :: begun = 0
  integer :: known = 0
  ! The phase that lasts now; none before the first begins and after the times are printed.
  integer :: current = 0

contains

  ! The time since the current phase began is that phase's.
  subroutine close_phase()
    integer(int64) :: now

    call system_clock(count=now)
    if (current > 0) counts(current) = counts(current) + max(0_int64, now - begun)
    begun = now
  end subroutine close_phase

  ! The phase of that name begins.
  subroutine fort_phase_begin(name)
    character(len=*), intent(in) :: name
    integer :: phase

    call close_phase()
    do phase = 1, known
      if (names(phase) == name) exit
    end do
    if (phase > most) error stop "The phase clock keeps no more phases"
    if (phase > known) then
      known = phase
      names(phase) = name
    end if
    current = phase
  end subroutine fort_phase_begin

  ! The current phase ends, and the time of each is printed, in the order in which they first began.
  subroutine fort_phase_report()
    integer(int64) :: rate
    integer :: phase

    call close_phase()
    current = 0
    call system_clock(count_rate=rate)
    if (rate <= 0) return
    do phase = 1, known
      write(output_unit, '(1x,a,a,a,f0.6)') "Wall clock time for ", trim(names(phase)), ": ", &
        real(counts(phase), real64) / real(rate, real64)
    end do
  end subroutine fort_phase_report

end module fort_phase_clock
