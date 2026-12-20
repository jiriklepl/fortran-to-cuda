program field_extents
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type :: point
    real(c_double) :: x
    integer(c_int) :: tag
  end type
  type(resident_domain) :: owner
  type(point), target :: grid(2, 3)
  integer(c_int64_t) :: first, second, reshaped
  integer(c_size_t) :: stride
  grid%x = reshape([1, 2, 3, 4, 5, 6], [2, 3])
  stride = int(storage_size(grid) / 8, c_size_t)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  first = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
    FORT_SCOPE_REAL64, .true., extents=[2_c_size_t, 3_c_size_t])
  second = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
    FORT_SCOPE_REAL64, .true., extents=[2_c_size_t, 3_c_size_t])
  reshaped = owner%bind_field(c_loc(grid(1, 1)%x), stride, 6_c_size_t, &
    FORT_SCOPE_REAL64, .true., extents=[3_c_size_t, 2_c_size_t])
  print '(l1)', first == second
  print '(l1)', first /= reshaped
  grid%x = 0
  call owner%observe_field(c_loc(grid(1, 1)%x), 6_c_size_t)
  print '(6f4.1)', grid%x
  call owner%close()
end program
