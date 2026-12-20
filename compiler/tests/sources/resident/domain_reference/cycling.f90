program cycling
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t) :: first(8), handle
  integer :: round, k, others
  others = 0
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  do round = 1, 4
    do k = 1, 8
      call owner%work(80_c_int64_t, [1, 1, 1], [k, 4, 4], values)
      handle = owner%bind_real32(values, lbound(values), .false., persistent=.true.)
      if (round == 1) first(k) = handle
      if (handle /= first(k)) others = others + 1
      call owner%work_done(values)
    enddo
  enddo
  print '(i0)', others
  call owner%close()
end program
