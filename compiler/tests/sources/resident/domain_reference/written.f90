program written
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  integer(c_int), target :: idx(4), jdx(4)
  integer(c_int64_t) :: first, second, before
  type(fort_scope_access) :: access
  type(c_ptr) :: device
  idx = [1, 2, 3, 4]
  jdx = [4, 3, 2, 1]
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  first = owner%bind(idx, lbound(idx), .true.)
  second = owner%bind(jdx, lbound(jdx), .true.)
  before = owner%written([first, second])
  call owner%observe([first, second])
  access%flags = FORT_SCOPE_READ_ALL
  call resident_require(fort_scope_device_begin(owner%context, first, access, device))
  call resident_require(fort_scope_device_end(owner%context, first))
  print '(l1)', owner%written([first, second]) == before
  call owner%host_takes([first])
  print '(l1)', owner%written([first, second]) == before
  print '(l1)', owner%written([second]) == owner%written([first, second])
  before = owner%written([first, second])
  access%flags = FORT_SCOPE_WRITE_ALL
  call resident_require(fort_scope_device_begin(owner%context, first, access, device))
  call resident_require(fort_scope_device_end(owner%context, first))
  print '(l1)', owner%written([first, second]) == before
  print '(l1)', owner%written([second]) < before
  call owner%close()
end program
