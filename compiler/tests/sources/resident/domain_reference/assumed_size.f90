program assumed_size
  use iso_c_binding
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), target :: values(12)
  integer(c_int64_t) :: before, middle, later

  values = 0
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  before = owner%bind_real32(values(:4), [1], .true.)
  middle = owner%bind_real32(values(5:8), [1], .true.)
  later = owner%bind_real32(values(9:), [1], .true.)

  call check_matrix(values(6:))
  call check_bounded(values(6:7))
  call check_vector(values(5:))
  call owner%close()
contains
  subroutine check_vector(x)
    real(c_float), target :: x(*)
    call check_handles(owner%held(x))
    call owner%release(x)
    if (.not. owner%kept([later])) error stop 'released later storage'
  end subroutine

  subroutine check_matrix(x)
    real(c_float), target :: x(2,*)
    call check_handles(owner%held(x))
  end subroutine

  subroutine check_handles(handles)
    integer(c_int64_t), intent(in) :: handles(:)
    if (any(handles == before)) error stop 'included earlier storage'
    if (.not. any(handles == middle)) error stop 'missed overlapping storage'
    if (.not. any(handles == later)) error stop 'missed later storage'
  end subroutine

  subroutine check_bounded(x)
    real(c_float), target :: x(:)
    integer(c_int64_t), allocatable :: handles(:)
    handles = owner%held(x)
    if (size(handles) /= 1 .or. any(handles /= middle)) error stop 'expected only middle'
    if (size(owner%held(x(:0))) /= 0) error stop 'included empty section'
  end subroutine
end program
