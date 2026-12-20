program large_slot
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t), pointer :: reserved(:)
  integer :: status
  allocate(reserved(1073741824_c_int64_t), stat=status)
  if (status /= 0) then
    print '(a)', 'unreserved'
    stop
  endif
  deallocate(reserved)
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  call owner%work(77_c_int64_t, [1, 1, 1], [2048, 1024, 1024], values)
  print '(i0)', owner%lent_bytes()
  call owner%work_done(values)
  print '(l1)', associated(values)
  call owner%close()
end program
