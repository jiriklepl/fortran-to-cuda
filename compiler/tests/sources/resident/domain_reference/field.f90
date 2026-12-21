program field
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type :: point
    real(c_double) :: x
    integer(c_int) :: tag
  end type
  type(resident_domain) :: owner
  type(point), target :: few(4)
  type(point), pointer :: many(:)
  integer(c_int64_t) :: handle
  few%x = [1, 2, 3, 4]
  call c_f_pointer(c_loc(few), many, [2147483648_c_int64_t])
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  handle = owner%bind_field(c_loc(few(1)%x), int(storage_size(few)/8, c_size_t), &
    4_c_size_t, FORT_SCOPE_REAL64, .true.)
  few%x = 0
  call owner%observe_field(c_loc(many(1)%x), size(many, kind=c_size_t))
  print '(4f4.1)', few%x
  call owner%close()
end program
