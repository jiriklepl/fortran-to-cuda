program host_objects_stamp
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type :: point
    real(c_double) :: x
  end type
  type(resident_domain) :: owner
  type(point), target :: first(2), second(2)
  integer(c_int64_t) :: before, handle
  integer(c_size_t) :: bytes
  first%x = [1, 2]
  second%x = [3, 4]
  bytes = int(size(first) * (storage_size(first) / 8), c_size_t)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  before = owner%stamp
  call owner%host_objects(.true.)
  print '(i0)', owner%stamp - before
  before = owner%stamp
  call owner%host_objects(.true., c_loc(second), bytes)
  print '(i0)', owner%stamp - before
  handle = owner%bind_field(c_loc(first(1)%x), &
    int(storage_size(first) / 8, c_size_t), 2_c_size_t, FORT_SCOPE_REAL64, .false.)
  before = owner%stamp
  call owner%host_objects(.false., c_loc(first), bytes)
  print '(i0)', owner%stamp - before
  before = owner%stamp
  call owner%host_objects(.true., c_loc(second), bytes)
  print '(i0)', owner%stamp - before
  before = owner%stamp
  call owner%host_objects(.true., c_loc(first), bytes)
  print '(i0)', owner%stamp - before
  call owner%close()
end program
