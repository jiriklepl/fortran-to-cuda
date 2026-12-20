program lent
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:), inner(:,:,:)
  integer :: k
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  do k = 1, 64
    call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
    values = 1
    call owner%work_done(values)
  enddo
  call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], values)
  call owner%work(78_c_int64_t, [1, 1, 1], [8, 8, 8], inner)
  call owner%work_done(inner)
  call owner%work_done(values)
  do k = 1, 3
    call owner%work(79_c_int64_t, [1, 1, 1], [16, 16, 16], values)
    call owner%work_done(values)
  enddo
  call owner%work(79_c_int64_t, [1, 1, 1], [4, 4, 4], values)
  call owner%work_done(values)
  print '(i0)', owner%lent_bytes()
  call owner%end_epoch()
  print '(i0)', owner%lent_bytes()
  call owner%begin_epoch(0_c_int)
  call owner%end_epoch()
  print '(i0)', owner%lent_bytes()
  call owner%close()
end program
