program empty
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), target :: a(8)
  real(c_float), pointer :: e(:,:,:)
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t) :: handle
  a = 0
  call c_f_pointer(c_loc(a), e, [2048, 0, 1024])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_real32(a, lbound(a), .true.)
  print '(l1)', owner%bind_real32(e, lbound(e), .true., tolerant=.true.) == 0
  print '(i0)', size(owner%held(e))
  call owner%release(e)
  print '(l1)', owner%kept([handle])
  call owner%work(77_c_int64_t, [1, 1, 1], [2048, 0, 1024], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  call owner%close()
end program
