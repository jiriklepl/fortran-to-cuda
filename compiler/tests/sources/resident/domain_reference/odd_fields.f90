program odd_fields
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type, bind(C) :: point
    integer(c_int32_t) :: cell
    real(c_float) :: weight
    real(c_double) :: flux
  end type
  type(point), target :: points(3)
  type(resident_domain) :: owner
  integer(c_size_t) :: stride
  integer(c_int64_t) :: cells, weights
  points%cell = [3, 5, 7]
  points%weight = [0.25, 0.5, 0.75]
  points%flux = 1
  stride = c_sizeof(points(1))
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  cells = owner%bind_field(c_loc(points(1)%cell), stride, 3_c_size_t, FORT_SCOPE_INTEGER32, .true.)
  weights = owner%bind_field(c_loc(points(1)%weight), stride, 3_c_size_t, FORT_SCOPE_REAL32, .true.)
  points%cell = 0
  points%weight = 0
  call owner%observe([cells, weights])
  print '(3i3)', points%cell
  print '(3f6.2)', points%weight
  print '(3f6.2)', points%flux
  call owner%close()
end program
