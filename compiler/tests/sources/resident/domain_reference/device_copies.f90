program device_copies
  use iso_c_binding
  use fort_scoped_memory
  use scoped_client
  use fort_resident_domain
  implicit none
  interface
    function fort_scope_test_reference_bytes() bind(C) result(bytes)
      import c_size_t
      integer(c_size_t) :: bytes
    end function
  end interface
  type(resident_domain) :: owner
  type(fort_scope_access) :: whole
  type(fort_scope_stats_v2) :: stats
  type(c_ptr) :: device
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t) :: handle
  integer :: k
  whole%flags = ior(FORT_SCOPE_WRITE_ALL, FORT_SCOPE_OVERWRITE_ALL)
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  do k = 1, 64
    call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
    handle = owner%bind_real32(values, lbound(values), .false., persistent=.true.)
    call resident_require(begin_access(owner%context, handle, whole, device))
    call resident_require(fort_scope_device_end(owner%context, handle))
    call owner%work_done(values)
  enddo
  call owner%end_epoch()
  call resident_require(fort_scope_stats_get_v2(owner%context, stats))
  print '(i0)', stats%allocated_bytes
  print '(i0)', fort_scope_test_reference_bytes()
  call owner%close()
  print '(i0)', fort_scope_test_reference_bytes()
end program
