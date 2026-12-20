program shifting
  use iso_c_binding
  use fort_scoped_memory
  use fort_resident_domain
  implicit none
  interface
    function fort_scope_layout_get(context, buffer, layout) bind(C) result(status)
      import c_int, c_int64_t, fort_scope_layout
      integer(c_int64_t), value :: context, buffer
      type(fort_scope_layout), intent(out) :: layout
      integer(c_int) :: status
    end function
  end interface
  type(resident_domain) :: owner
  type(fort_scope_layout) :: layout
  real(c_float), pointer, contiguous :: values(:,:,:)
  integer(c_int64_t) :: handles(64)
  integer :: k
  call owner%begin_epoch(0_c_int, 268435456_c_size_t)
  do k = 1, 64
    call owner%work(77_c_int64_t, [k, 1, 1], [k + 63, 64, 64], values)
    values = 1
    handles(k) = owner%bind_real32(values, lbound(values), .true., persistent=.true.)
    call owner%work_done(values)
  enddo
  call owner%end_epoch()
  print '(i0)', owner%lent_bytes()
  do k = 1, 64
    print '(i0,1x,l1)', fort_scope_layout_get(owner%context, handles(k), layout), owner%kept([handles(k)])
  enddo
  call owner%close()
end program
