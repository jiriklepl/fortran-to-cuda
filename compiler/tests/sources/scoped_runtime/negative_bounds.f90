program caller
  use iso_c_binding
  use fort_scoped_memory
  implicit none
  real(c_double), target :: host(-2:5)
  real(c_double), pointer :: device(:)
  integer(c_size_t), target :: extents(1)=[8_c_size_t]
  integer(c_int64_t), target :: lower(1)=[-2_c_int64_t]
  integer(c_int64_t) :: context, buffer
  type(fort_scope_layout) :: layout
  type(fort_scope_access) :: effects
  type(fort_scope_stats_v2) :: stats
  type(c_ptr) :: pointer
  integer :: i
  do i=-2,5
    host(i)=real(i,c_double)
  end do
  call check(fort_scope_create(0_c_int,context))
  layout=fort_scope_layout(1, FORT_SCOPE_REAL64, 8_c_size_t, c_loc(host), &
                          c_loc(extents), c_loc(lower), 1_c_int64_t)
  call check(fort_scope_register(context,1_c_int64_t,1_c_int64_t,layout,1_c_int,buffer))
  effects%flags=ior(FORT_SCOPE_READ_ALL,FORT_SCOPE_WRITE_ALL)
  call check(fort_scope_device_begin(context,buffer,effects,pointer))
  call c_f_pointer(pointer,device,[8])
  device=device+10
  call check(fort_scope_device_end(context,buffer))
  effects%flags=FORT_SCOPE_READ_ALL
  call check(fort_scope_host_begin(context,buffer,effects))
  do i=-2,5
    if (host(i)/=real(i+10,c_double)) error stop 'incorrect mirror'
  end do
  call check(fort_scope_host_end(context,buffer))
  call check(fort_scope_device_begin(context,buffer,effects,pointer))
  call check(fort_scope_device_end(context,buffer))
  call check(fort_scope_stats_get_v2(context,stats))
  if (stats%uploads/=1 .or. stats%downloads/=1) error stop 'redundant copies'
  call check(fort_scope_close(context))
contains
  subroutine check(status)
    integer(c_int), intent(in) :: status
    if (status/=FORT_SCOPE_OK) error stop 'runtime status'
  end subroutine
end program
