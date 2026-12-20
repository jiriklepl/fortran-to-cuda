
program test
  use iso_c_binding
  use fort_scoped_memory
  use scoped_client
  use fort_resident_domain
  implicit none
  interface
    integer(c_int) function available() bind(C)
      import c_int
    end function
    integer(c_int) function enqueue(context,work,output,value) bind(C)
      import c_int,c_int64_t,c_double
      integer(c_int64_t),value :: context,work,output
      real(c_double),value :: value
    end function
    integer(c_int) function enqueue_held(context,work,output,value) bind(C)
      import c_int,c_int64_t,c_double
      integer(c_int64_t),value :: context,work,output
      real(c_double),value :: value
    end function
    integer(c_int64_t) function held(context) bind(C)
      import c_int64_t
      integer(c_int64_t),value :: context
    end function
  end interface
  type(resident_domain) :: owner
  type(fort_scope_stats_v2) :: stats
  real(c_double),pointer,contiguous :: work(:,:,:),other(:,:,:)
  real(c_double),target :: output(-2:254,4:16,-7:-5)=0
  type(c_ptr) :: address
  integer(c_int64_t) :: handle,original,result_handle,other_handle,waits,downloads
  integer :: i
  character(20) :: mode
  if (available()==0) stop 77
  call get_command_argument(1,mode)
  if (trim(mode)=='status') call resident_require(FORT_SCOPE_UNINITIALIZED)
  call owner%begin_epoch(0_c_int,8388608_c_size_t)
  result_handle=owner%bind_real64(output,lbound(output),.true.,origin='test::output')
  if (trim(mode)=='type') then
    handle=owner%register_storage(c_loc(output),shape(output,kind=c_size_t),int(lbound(output),c_int64_t), &
                                  FORT_SCOPE_INTEGER32,4_c_size_t,.true.,.false.,'test::mask')
    error stop 'type change accepted'
  endif
  if (trim(mode)=='persistent') then
    handle=owner%bind_real64(output,lbound(output),.true.,persistent=.true.)
    error stop 'persistence change accepted'
  endif
  if (trim(mode)=='rank') then
    handle=owner%register_storage(c_loc(output),[size(output,kind=c_size_t)],[1_c_int64_t], &
                                  FORT_SCOPE_REAL64,8_c_size_t,.true.,.false.)
    error stop 'rank change accepted'
  endif
  if (trim(mode)=='shape') then
    handle=owner%bind_real64(output(:,:,-7:-6),lbound(output),.true.)
    error stop 'shape change accepted'
  endif
  if (trim(mode)=='retire') then
    ! The site keeps one idle slot (FORT_RESIDENT_WORK_SHAPES=1).
    call owner%work(19_c_int64_t,lbound(output),ubound(output),work)
    handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
    call resident_require(enqueue_held(owner%context,handle,result_handle,3.0_c_double))
    if (held(owner%context)/=2) error stop 'kernels not held back'
    call owner%work_done(work)
    call resident_require(fort_scope_stats_get_v2(owner%context,stats))
    waits=stats%waits; downloads=stats%downloads
    ! A shape of as many elements: when its slot comes back, the site retires the slot that the held kernels use.
    call owner%work(19_c_int64_t,[1,1,1],[13,257,3],other)
    if (held(owner%context)/=2) error stop 'slot retired before the site was over its limit'
    call owner%work_done(other)
    if (held(owner%context)/=0) error stop 'slot retired before its kernels were submitted'
    call resident_require(fort_scope_stats_get_v2(owner%context,stats))
    if (stats%waits/=waits+1) error stop 'slot retired without waiting for its kernels'
    if (stats%downloads/=downloads) error stop 'dead values of a retired slot downloaded'
    if (owner%kept([handle])) error stop 'retired slot still kept'
    ! The slot that stays is lent again.
    call owner%work(19_c_int64_t,[1,1,1],[13,257,3],other)
    other_handle=owner%bind_real64(other,lbound(other),.false.,persistent=.true.)
    call resident_require(enqueue_held(owner%context,other_handle,result_handle,4.0_c_double))
    call owner%work_done(other)
    call owner%close()
    if (any(output/=7)) error stop 'kernels of a retired slot lost their values'
    print '(a)','PASS retired slot'
    stop
  endif
  do i=1,40
    call owner%work(17_c_int64_t,lbound(output),ubound(output),work)
    if (any(lbound(work)/=lbound(output)).or.any(ubound(work)/=ubound(output))) error stop 'bounds'
    handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
    if (i==1) then
      original=handle; address=c_loc(work)
    endif
    if (handle/=original.or..not.c_associated(address,c_loc(work))) error stop 'not reused'
    if (trim(mode)=='overlap') then
      ! A call that is still under way has the storage: a second one, of a recursive procedure, gets its own.
      call owner%work(17_c_int64_t,lbound(output),ubound(output),other)
      if (associated(other,work)) error stop 'storage lent twice'
      call owner%work_done(other)
      call owner%work_done(work)
      print '(a)','PASS second use of a site'
      stop
    endif
    call resident_require(enqueue(owner%context,handle,result_handle,real(i,c_double)))
    call owner%work_done(work)
    if (associated(work)) error stop 'borrow not revoked'
  enddo
  call resident_require(fort_scope_stats_get_v2(owner%context,stats))
  if (stats%allocations/=2.or.stats%uploads/=1.or.stats%downloads/=0.or.stats%waits/=0) then
    print *,stats
    error stop 'unexpected allocation, payload movement or synchronization'
  endif
  ! Different layout and different site cannot alias the old allocation.
  call owner%work(17_c_int64_t,[1,1,1],[5,3,2],other)
  if (c_associated(address,c_loc(other))) error stop 'shape alias'
  call owner%work_done(other)
  call owner%work(18_c_int64_t,lbound(output),ubound(output),other)
  other_handle=owner%bind_real64(other,lbound(other),.false.,persistent=.true.)
  if (other_handle==original) error stop 'site alias'
  call owner%work_done(other)
  call owner%end_epoch()
  if (any(output/=820)) error stop 'queued consumer lost previous values'
  call resident_require(fort_scope_stats_get_v2(owner%context,stats))
  if (stats%downloads/=1.or.stats%download_bytes/=size(output)*8) error stop 'private workspace downloaded'
  call owner%begin_epoch(0_c_int,8388608_c_size_t)
  call owner%work(17_c_int64_t,lbound(output),ubound(output),work)
  handle=owner%bind_real64(work,lbound(work),.false.,persistent=.true.)
  if (handle/=original) error stop 'workspace lost at epoch boundary'
  result_handle=owner%bind_real64(output,lbound(output),.true.)
  call resident_require(enqueue(owner%context,handle,result_handle,2.0_c_double))
  call owner%work_done(work)
  call owner%close()
  if (any(output/=822).or.owner%active.or.owner%domain/=0) error stop 'close ordering'
  print *, 'PASS domain-owned workspace'
end program
