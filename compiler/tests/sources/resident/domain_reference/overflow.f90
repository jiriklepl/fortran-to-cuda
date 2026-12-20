program overflow
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  call owner%work(77_c_int64_t, [1, 1, 1], [2097152, 2097152, 2097152], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  call owner%close()
end program
