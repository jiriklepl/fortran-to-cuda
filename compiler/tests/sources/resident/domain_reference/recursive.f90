module recursion
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  logical :: intact = .true.
contains
  recursive subroutine descend(depth)
    integer, intent(in) :: depth
    real(c_float), pointer, contiguous :: values(:,:,:), other(:,:,:)
    integer(c_int64_t) :: handle
    integer :: k
    call owner%work(81_c_int64_t, [1, 1, 1], [min(depth, 4), 8, 8], values)
    values = depth
    handle = owner%bind_real32(values, lbound(values), .true., persistent=.true.)
    if (depth < 5) then
      call descend(depth + 1)
    else
      do k = 1, 4
        call owner%work(81_c_int64_t, [1, 1, 1], [10 + k, 8, 8], other)
        other = -1
        call owner%work_done(other)
      enddo
    endif
    if (.not. owner%kept([handle]) .or. any(values /= depth)) intact = .false.
    call owner%work_done(values)
  end subroutine
end module

program recursive
  use recursion
  implicit none
  real(c_float), pointer, contiguous :: values(:,:,:)
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  call descend(1)
  print '(l1)', intact
  print '(i0)', owner%lent_bytes()
  call owner%work(81_c_int64_t, [1, 1, 1], [20, 8, 8], values)
  call owner%work_done(values)
  print '(i0)', owner%lent_bytes()
  call owner%close()
end program
