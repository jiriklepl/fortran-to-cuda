! Caller-owned storage epochs over the authoritative scoped runtime.
! This table caches allocation handles, never replica validity or completion.
module fort_resident_domain
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fort_scoped_memory
  !$ use omp_lib, only: omp_get_max_threads, omp_set_num_threads
  implicit none
  private
  public :: resident_domain, resident_require

  type :: registered_storage
    integer(c_int64_t) :: identity=0, handle=0
    ! The domain's stamp when host code last got the array to change it.
    integer(c_int64_t) :: touched=0
    integer(c_int) :: element_type=0
    integer(c_size_t) :: element_bytes=0
    integer(c_size_t), allocatable :: extents(:)
    character(:), allocatable :: origin
    logical :: persistent=.false.
  end type

  ! Compiler-owned temporaries. The domain owns their backing allocation until
  ! close; a source invocation borrows a slot, not its storage lifetime. Replica
  ! validity and queued users remain exclusively in the scoped runtime.
  type :: work_real32_3_slot
    integer(c_int64_t) :: site=0,handle=0
    real(c_float), pointer, contiguous :: values(:,:,:)=>null()
    logical :: borrowed=.false.
  end type

  type :: work_real64_3_slot
    integer(c_int64_t) :: site=0,handle=0
    real(c_double), pointer, contiguous :: values(:,:,:)=>null()
    logical :: borrowed=.false.
  end type

  type :: work_integer32_3_slot
    integer(c_int64_t) :: site=0,handle=0
    integer(c_int), pointer, contiguous :: values(:,:,:)=>null()
    logical :: borrowed=.false.
  end type

  ! One numeric field of the elements of an array of derived type. Its values
  ! are strided through the structures, so the domain keeps a contiguous copy
  ! that the runtime manages like any bound array, and writes the copy back to
  ! the structures whenever the host needs them.
  type :: field_mirror
    integer(c_intptr_t) :: first=0
    integer(c_size_t) :: stride=0, count=0, bytes=0
    integer(c_int) :: element_type=0
    integer(c_int64_t) :: handle=0, touched=0
    logical :: written=.false.
    integer(c_int32_t), pointer :: integers(:)=>null()
    real(c_float), pointer :: singles(:)=>null()
    real(c_double), pointer :: doubles(:)=>null()
  end type

  ! What is to run when the domain closes (see at_close).
  type :: closing_hook
    procedure(closing), pointer, nopass :: run=>null()
  end type

  type :: resident_domain
    integer(c_int64_t) :: domain=0, context=0, generation=0
    ! Advances whenever host code may have changed bound values: at every
    ! publication and host access. A caller that checked something about index
    ! values can keep its answer while generation and stamp are unchanged, or
    ! while generation and what changed says of the arrays it read are (the
    ! stamp of the last publication or of their last host access).
    integer(c_int64_t) :: stamp=0, published=0
    logical :: active=.false.
    ! The team size to give back when the epoch ends, if the epoch narrowed it.
    integer, private :: outer_threads=0
    ! How many stays for a part of the computation are open, the one that began the epoch first.
    integer, private :: stays=0
    type(closing_hook), allocatable, private :: hooks(:)
    type(registered_storage), allocatable, private :: storage(:)
    ! Where a tolerant binding was declined, each place once: its report was made.
    character(len=96), allocatable, private :: declined_origins(:)
    type(field_mirror), allocatable, private :: mirrors(:)
    ! Blocks a field copy could not use because the memory is still registered
    ! for an array its owner has freed. They stay allocated until the next
    ! publication so that neither the allocator nor that registration's
    ! download can reach anything else through them.
    type(field_mirror), allocatable, private :: avoided(:)
    type(work_real32_3_slot), allocatable, private :: work3_f32(:)
    type(work_real64_3_slot), allocatable, private :: work3(:)
    type(work_integer32_3_slot), allocatable, private :: work3_i32(:)
  contains
    procedure :: begin_epoch
    procedure :: begin_stay
    procedure :: end_stay
    procedure :: at_close
    procedure :: unclaimed
    procedure :: register_storage
    procedure :: bind_real32
    procedure :: bind_real64
    generic :: bind_real => bind_real32, bind_real64
    procedure :: bind_integer32
    procedure :: bind_logical32
    generic :: bind => bind_real32, bind_real64, bind_integer32
    procedure :: bind_field
    procedure :: observe_field
    procedure :: held
    procedure :: kept
    procedure :: observe
    procedure :: host_begin
    procedure :: changed
    procedure :: host_end
    procedure :: host_modify
    procedure :: host_done
    procedure :: release_real32
    procedure :: release_real64
    procedure :: release_integer32
    generic :: release_real => release_real32, release_real64
    generic :: release => release_real32, release_real64, release_integer32
    procedure :: acquire_work_real32_3
    procedure :: acquire_work_real64_3
    generic :: acquire_work_real_3 => acquire_work_real32_3, acquire_work_real64_3
    procedure :: release_work_real32_3
    procedure :: release_work_real64_3
    generic :: release_work_real_3 => release_work_real32_3, release_work_real64_3
    procedure :: work_real32_3
    procedure :: work_real64_3
    procedure :: work_integer32_3
    generic :: work => work_real32_3, work_real64_3, work_integer32_3
    procedure :: work_done_real32_3
    procedure :: work_done_real64_3
    procedure :: work_done_integer32_3
    generic :: work_done => work_done_real32_3, work_done_real64_3, work_done_integer32_3
    procedure :: publish
    procedure :: end_epoch
    procedure :: close
  end type

  abstract interface
    subroutine closing(domain)
      import :: resident_domain
      class(resident_domain), intent(inout) :: domain
    end subroutine
  end interface
contains
  subroutine resident_require(status)
    integer(c_int), intent(in) :: status
    character(len=16) :: name
    if (status /= FORT_SCOPE_OK) then
      select case(status)
      case(FORT_SCOPE_ARGUMENT)
        name='ARGUMENT'
      case(FORT_SCOPE_STALE)
        name='STALE'
      case(FORT_SCOPE_ALIAS)
        name='ALIAS'
      case(FORT_SCOPE_RESOURCE)
        name='RESOURCE'
      case(FORT_SCOPE_BOUNDARY)
        name='BOUNDARY'
      case(FORT_SCOPE_EXECUTION)
        name='EXECUTION'
      case(FORT_SCOPE_UNINITIALIZED)
        name='UNINITIALIZED'
      case(FORT_SCOPE_STATE)
        name='STATE'
      case default
        name='UNKNOWN'
      end select
      write(error_unit,'(a,a,a,i0,a)') 'Resident runtime failed: ',trim(name),' (status ',status, &
                                      '); source work will not be replayed.'
      call explain()
      error stop 'resident execution failure'
    endif
  end subroutine

  ! What the runtime said about its last failure on this thread.
  subroutine explain()
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: message
    integer :: length
    message=fort_scope_error()
    if (.not. c_associated(message)) return
    call c_f_pointer(message,text,[512])
    length=0
    do while (length < 511)
      if (text(length+1) == c_null_char) exit
      length=length+1
    enddo
    if (length > 0) write(error_unit,'(a,512a1)') 'Runtime: ',text(:length)
  end subroutine

  ! keep_team is for an epoch during which the host still does its parallel
  ! work: such an epoch leaves the OpenMP team as it is (see narrow_team).
  !
  ! budget is the device memory the domain may hold, in bytes. A caller that
  ! states none gets what the device has free when the domain is created (or
  ! FORT_RESIDENT_DEVICE_BUDGET): the domain then takes memory as arrays reach
  ! the device and moves the least recently used ones back when it runs out.
  subroutine begin_epoch(self, device, budget, keep_team)
    class(resident_domain), intent(inout) :: self
    integer(c_int), intent(in) :: device
    integer(c_size_t), optional, intent(in) :: budget
    logical, optional, intent(in) :: keep_team
    integer(c_size_t) :: bytes
    if (self%active) error stop 'nested storage epoch'
    if (self%domain == 0) then
      if (present(budget)) then
        bytes=budget
      else
        call resident_require(fort_scope_device_budget_default_v1(device,bytes))
      endif
      call resident_require(fort_scope_domain_create_v1(device,self%domain))
      call resident_require(fort_scope_create_in_domain_v1(self%domain,self%context))
      call resident_require(fort_scope_set_device_budget(self%context,bytes))
      allocate(self%storage(0))
    endif
    if (self%generation == huge(self%generation)) error stop 'storage generation overflow'
    self%generation = self%generation + 1
    self%active = .true.
    if (present(keep_team)) then
      if (keep_team) return
    endif
    call narrow_team(self)
  end subroutine

  ! A stay for a part of the computation: values are kept on the device from
  ! here to the matching end_stay, unless they already are, and then neither
  ! does anything. Without wanted, nothing begins here either. The host goes on
  ! with its parallel work around such a part, so its team is left as it is.
  subroutine begin_stay(self, wanted, device, budget)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: wanted
    integer(c_int), intent(in) :: device
    integer(c_size_t), optional, intent(in) :: budget
    if (self%stays > 0) then
      self%stays = self%stays + 1
    else if (wanted .and. .not. self%active) then
      call self%begin_epoch(device,budget,keep_team=.true.)
      self%stays = 1
    endif
  end subroutine

  subroutine end_stay(self)
    class(resident_domain), intent(inout) :: self
    if (self%stays == 0) return
    self%stays = self%stays - 1
    if (self%stays == 0 .and. self%active) call self%end_epoch()
  end subroutine

  ! Device state that is not the domain's but lives on its device and within
  ! its budget, such as a library's solver, has to go before the domain does.
  ! run is called once when the domain closes, with every value back on the
  ! host and all queued work through.
  subroutine at_close(self, run)
    class(resident_domain), intent(inout) :: self
    procedure(closing) :: run
    type(closing_hook), allocatable :: hooks(:)
    integer :: i
    if (.not. allocated(self%hooks)) allocate(self%hooks(0))
    do i=1,size(self%hooks)
      if (associated(self%hooks(i)%run,run)) return
    enddo
    allocate(hooks(size(self%hooks)+1))
    hooks(:size(self%hooks))=self%hooks
    hooks(size(hooks))%run=>run
    call move_alloc(hooks,self%hooks)
  end subroutine

  ! The part of the budget that nothing claims now: the cap to give a library
  ! that sizes its own device workspace.
  function unclaimed(self) result(bytes)
    class(resident_domain), intent(in) :: self
    integer(c_size_t) :: bytes, budget
    if (self%domain == 0) error stop 'budget of a domain that has no epoch yet'
    call resident_require(fort_scope_domain_budget_get_v1(self%domain,budget,bytes))
  end function

  ! While values stay on the device the host runs serial code between kernels,
  ! and each parallel region it still enters wakes the whole team. The epoch
  ! therefore narrows the team to FORT_RESIDENT_HOST_THREADS, when that is set,
  ! and gives the application its own count back when it ends. The count the
  ! application starts with is not the place to save: it can decide results,
  ! as a parallel random initialization does.
  subroutine narrow_team(self)
    class(resident_domain), intent(inout) :: self
    character(len=16) :: text
    integer :: wanted, status
    call get_environment_variable('FORT_RESIDENT_HOST_THREADS', text, status=status)
    if (status /= 0) return
    read(text, *, iostat=status) wanted
    if (status /= 0 .or. wanted < 1) error stop 'FORT_RESIDENT_HOST_THREADS must be a positive integer'
    !$ if (wanted < omp_get_max_threads()) then
    !$   self%outer_threads = omp_get_max_threads()
    !$   call omp_set_num_threads(wanted)
    !$ endif
  end subroutine

  function storage_type_name(element_type) result(name)
    integer(c_int), intent(in) :: element_type
    character(len=12) :: name
    select case(element_type)
    case(FORT_SCOPE_BYTES)
      name='bytes'
    case(FORT_SCOPE_REAL32)
      name='real32'
    case(FORT_SCOPE_REAL64)
      name='real64'
    case(FORT_SCOPE_INTEGER32)
      name='integer32'
    case(FORT_SCOPE_LOGICAL)
      name='logical'
    case default
      name='unknown'
    end select
  end function

  subroutine report_storage_conflict(self, item, extents, element_type, element_bytes, persistent, origin)
    class(resident_domain), intent(in) :: self
    type(registered_storage), intent(in) :: item
    integer(c_size_t), intent(in) :: extents(:), element_bytes
    integer(c_int), intent(in) :: element_type
    logical, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    character(:), allocatable :: requested_origin
    requested_origin='unknown'
    if (present(origin)) requested_origin=origin
    write(error_unit,'(a,i0,a,i0,a,i0)') 'Resident storage conflict: address=',item%identity, &
                                         ' domain=',self%domain,' epoch=',self%generation
    write(error_unit,*) 'Registered: origin=',item%origin,' type=',trim(storage_type_name(item%element_type)), &
                        ' bytes=',item%element_bytes,' persistent=',item%persistent,' extents=',item%extents
    write(error_unit,*) 'Requested: origin=',requested_origin,' type=',trim(storage_type_name(element_type)), &
                        ' bytes=',element_bytes,' persistent=',persistent,' extents=',extents
  end subroutine

  ! With collision present, host is a block the caller has just allocated for
  ! itself: storage already registered at or across it belongs to an array that
  ! no longer exists. The function then returns no handle and sets collision,
  ! so that the caller can take another block.
  !
  ! With declined present, storage that cannot be kept as it is asked for is
  ! no error: an empty array, or storage that shares memory with storage the
  ! domain lends (see make_room for other storage that stands in the way).
  ! The function returns no handle and sets declined; the caller leaves its
  ! statements to the host.
  function register_storage(self, host, extents, lower, element_type, element_bytes, initialized, persistent, origin, &
                            collision, declined) result(handle)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: host
    integer(c_size_t), target, intent(in) :: extents(:)
    integer(c_int64_t), target, intent(in) :: lower(:)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    logical, intent(in) :: initialized, persistent
    character(*), optional, intent(in) :: origin
    logical, optional, intent(out) :: collision, declined
    integer(c_int64_t) :: handle, allocation_id, generation
    type(fort_scope_layout) :: layout
    type(registered_storage) :: item
    integer(c_int) :: status
    integer :: i
    handle=0
    if (present(collision)) collision=.false.
    if (present(declined)) declined=.false.
    if (.not. self%active) error stop 'registration outside a storage epoch'
    if (size(extents) /= size(lower)) error stop 'invalid resident allocation'
    if (any(extents == 0) .or. .not. c_associated(host)) then
      if (.not. present(declined)) error stop 'invalid or empty resident allocation'
      declined=.true.
      return
    endif
    allocation_id = transfer(host,allocation_id)
    if (.not. present(collision)) then
      ! The usual case first: the array is kept as it is bound. Kept storage shares no memory, so
      ! nothing else stands in the way then.
      do i=1,size(self%storage)
        if (self%storage(i)%identity /= allocation_id) cycle
        if (self%storage(i)%element_type /= element_type .or. self%storage(i)%element_bytes /= element_bytes .or. &
            (persistent .and. .not. self%storage(i)%persistent)) exit
        if (size(self%storage(i)%extents) /= size(extents)) exit
        if (any(self%storage(i)%extents /= extents)) exit
        if (present(origin)) then
          if (self%storage(i)%origin=='unknown') self%storage(i)%origin=origin
        endif
        handle = self%storage(i)%handle
        return
      enddo
    endif
    if (present(declined)) call make_room(self,allocation_id,extents,element_type,element_bytes,origin)
    do i=1,size(self%storage)
      if (self%storage(i)%identity /= allocation_id) cycle
      if (present(collision)) then
        collision=.true.
        return
      endif
      ! Storage the domain keeps may be bound like any array by the code it is lent to.
      if (self%storage(i)%element_type /= element_type .or. self%storage(i)%element_bytes /= element_bytes .or. &
          (persistent .and. .not. self%storage(i)%persistent)) then
        if (decline()) return
        call report_storage_conflict(self,self%storage(i),extents,element_type,element_bytes,persistent,origin)
        error stop 'storage contract changed inside an epoch'
      endif
      if (size(self%storage(i)%extents) /= size(extents)) then
        if (decline()) return
        call report_storage_conflict(self,self%storage(i),extents,element_type,element_bytes,persistent,origin)
        error stop 'storage rank changed inside an epoch'
      endif
      if (any(self%storage(i)%extents /= extents)) then
        if (decline()) return
        call report_storage_conflict(self,self%storage(i),extents,element_type,element_bytes,persistent,origin)
        error stop 'storage shape changed inside an epoch'
      endif
      ! Complete-array dummy rebasing does not change allocation identity.
      ! Numerical entries pass their own logical origins as scalar arguments;
      ! external tasks validate the canonical layout established by the owner.
      if (present(origin)) then
        if (self%storage(i)%origin=='unknown') self%storage(i)%origin=origin
      endif
      handle = self%storage(i)%handle
      return
    enddo
    layout%rank=size(extents); layout%element_type=element_type; layout%element_bytes=element_bytes
    layout%host=host; layout%extents=c_loc(extents); layout%lower_bounds=c_loc(lower)
    generation=self%generation
    if (persistent) generation=1
    status=fort_scope_register(self%context,allocation_id,generation,layout, &
                               merge(1_c_int,0_c_int,initialized),handle)
    if (status == FORT_SCOPE_ALIAS) then
      if (present(collision)) then
        collision=.true.
        handle=0
        return
      endif
      if (decline()) return
      call report_overlap(self,allocation_id,product(extents)*element_bytes,origin)
    endif
    call resident_require(status)
    item%identity=allocation_id; item%handle=handle; item%element_type=element_type
    item%element_bytes=element_bytes; item%extents=extents; item%persistent=persistent
    item%origin='unknown'
    if (present(origin)) item%origin=origin
    self%storage=[self%storage,item]
  contains
    ! Whether the caller takes no for an answer. The first time a place gets it, the standard error says
    ! which storage stood in the way: the statements there run on the host from now on, which is slower.
    logical function decline()
      character(len=96) :: place
      decline=present(declined)
      if (.not. decline) return
      declined=.true.
      handle=0
      place='unknown'
      if (present(origin)) place=origin
      if (.not. allocated(self%declined_origins)) allocate(self%declined_origins(0))
      if (any(self%declined_origins == place)) return
      self%declined_origins=[self%declined_origins,place]
      write(error_unit,'(a,a,a)') 'Resident array cannot be kept on the device as it is bound at ',trim(place), &
        '; the statements there run on the host.'
      call report_overlap(self,allocation_id,product(extents)*element_bytes,origin)
    end function
  end function

  ! An array is kept as it is bound: by its first element, its extents and its
  ! type. Where an entry binds storage of which the domain keeps something in
  ! another way (a part of the array, the array that this is a part of, or the
  ! same memory under another shape), what is kept comes up to date on the
  ! host and is forgotten, and the array is kept as it is bound now. Two
  ! places that bind one array in two ways so pay for its way to the host and
  ! back each time one follows the other, and for nothing else; the first
  ! time it happens at a place, the standard error says so. Storage that the
  ! domain lends stays: a binding across it is declined.
  subroutine make_room(self, address, extents, element_type, element_bytes, origin)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: address
    integer(c_size_t), intent(in) :: extents(:)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    character(*), optional, intent(in) :: origin
    logical, allocatable :: other(:)
    integer(c_int64_t), allocatable :: handles(:)
    integer(c_int64_t) :: first, bytes
    character(len=96) :: place
    integer :: i
    if (.not. allocated(self%storage)) return
    bytes=int(product(extents)*element_bytes,c_int64_t)
    allocate(other(size(self%storage)))
    do i=1,size(self%storage)
      first=self%storage(i)%identity
      other(i)=address < first+int(product(self%storage(i)%extents)*self%storage(i)%element_bytes,c_int64_t) &
               .and. first < address+bytes
      if (.not. other(i) .or. first /= address) cycle
      if (self%storage(i)%element_type /= element_type .or. self%storage(i)%element_bytes /= element_bytes) cycle
      if (size(self%storage(i)%extents) /= size(extents)) cycle
      ! The array as it is kept already.
      if (all(self%storage(i)%extents == extents)) other(i)=.false.
    enddo
    if (.not. any(other)) return
    if (any(other .and. self%storage%persistent)) return
    place='unknown'
    if (present(origin)) place=origin
    if (.not. allocated(self%declined_origins)) allocate(self%declined_origins(0))
    if (.not. any(self%declined_origins == place)) then
      self%declined_origins=[self%declined_origins,place]
      write(error_unit,'(a,a,a)') 'Resident array is kept on the device anew as it is bound at ',trim(place), &
        '; what was kept of its memory in another way came back to the host:'
      do i=1,size(self%storage)
        if (other(i)) write(error_unit,'(a,a,a,i0,a,i0)') '  kept: origin=',trim(self%storage(i)%origin), &
          ' address=',self%storage(i)%identity,' bytes=',product(self%storage(i)%extents)*self%storage(i)%element_bytes
      enddo
    endif
    handles=pack(self%storage%handle,other)
    call self%observe(handles)
    do i=1,size(handles)
      call resident_require(fort_scope_unregister(self%context,handles(i)))
    enddo
    self%storage=pack(self%storage,.not. other)
  end subroutine

  ! Name the registered storage that overlaps count bytes at address. The
  ! runtime refuses two registrations that share host memory; without the
  ! names the refusal cannot be traced to its array.
  subroutine report_overlap(self, address, count, origin)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: address
    integer(c_size_t), intent(in) :: count
    character(*), optional, intent(in) :: origin
    character(:), allocatable :: requested
    integer(c_int64_t) :: other, bytes
    integer :: i, found
    requested='unknown'
    if (present(origin)) requested=origin
    write(error_unit,'(a,a,a,i0,a,i0,a,i0,a,i0)') 'Resident storage overlap: origin=',requested,' address=',address, &
      ' bytes=',count,' domain=',self%domain,' epoch=',self%generation
    found=0
    do i=1,size(self%storage)
      other=self%storage(i)%identity
      bytes=int(product(self%storage(i)%extents)*self%storage(i)%element_bytes,c_int64_t)
      if (address+int(count,c_int64_t) <= other .or. other+bytes <= address) cycle
      found=found+1
      write(error_unit,'(a,a,a,i0,a,i0,a,l1)') '  registered: origin=',self%storage(i)%origin,' address=',other, &
        ' bytes=',bytes,' persistent=',self%storage(i)%persistent
    enddo
    if (found==0) write(error_unit,'(a)') '  registered: by storage this domain has no record of'
  end subroutine

  ! An array is taken by the address of its first element and its extents. The
  ! procedures that take application arrays do not declare them CONTIGUOUS:
  ! for an actual argument it cannot see to be contiguous, a compiler may then
  ! hand over a packed copy, whose address is not the array's and dies with
  ! the call. Whether the array is contiguous is asked when it is bound.
  ! A tolerant binding answers with no handle (0) where the array cannot be
  ! kept as it is: see register_storage.
  function bind_real32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    real(c_float), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    logical, optional, intent(in) :: tolerant
    integer(c_int64_t) :: handle
    logical :: saved, forgiving, declined
    forgiving=.false.
    if (present(tolerant)) forgiving=tolerant
    handle=0
    if (forgiving) then
      ! Nothing of an empty array or of a strided section can be kept: the caller hears so.
      if (size(values)==0) return
      if (.not. is_contiguous(values)) return
    endif
    if (.not. is_contiguous(values)) error stop 'a strided array section cannot be kept on the device'
    saved=.false.
    if (present(persistent)) saved=persistent
    if (forgiving) then
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_REAL32,4_c_size_t,initialized,saved,origin,declined=declined)
    else
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_REAL32,4_c_size_t,initialized,saved,origin)
    endif
  end function

  function bind_real64(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    real(c_double), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    logical, optional, intent(in) :: tolerant
    integer(c_int64_t) :: handle
    logical :: saved, forgiving, declined
    forgiving=.false.
    if (present(tolerant)) forgiving=tolerant
    handle=0
    if (forgiving) then
      ! Nothing of an empty array or of a strided section can be kept: the caller hears so.
      if (size(values)==0) return
      if (.not. is_contiguous(values)) return
    endif
    if (.not. is_contiguous(values)) error stop 'a strided array section cannot be kept on the device'
    saved=.false.
    if (present(persistent)) saved=persistent
    if (forgiving) then
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_REAL64,8_c_size_t,initialized,saved,origin,declined=declined)
    else
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_REAL64,8_c_size_t,initialized,saved,origin)
    endif
  end function

  function bind_integer32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    integer(c_int), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    logical, optional, intent(in) :: tolerant
    integer(c_int64_t) :: handle
    logical :: saved, forgiving, declined
    forgiving=.false.
    if (present(tolerant)) forgiving=tolerant
    handle=0
    if (forgiving) then
      ! Nothing of an empty array or of a strided section can be kept: the caller hears so.
      if (size(values)==0) return
      if (.not. is_contiguous(values)) return
    endif
    if (.not. is_contiguous(values)) error stop 'a strided array section cannot be kept on the device'
    saved=.false.
    if (present(persistent)) saved=persistent
    if (forgiving) then
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_INTEGER32,4_c_size_t,initialized,saved,origin,declined=declined)
    else
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_INTEGER32,4_c_size_t,initialized,saved,origin)
    endif
  end function

  ! A default LOGICAL array is kept as the words it is stored in: an entry
  ! reads one as whether it is not zero, and stores one or zero.
  function bind_logical32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    logical(c_int), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    logical, optional, intent(in) :: tolerant
    integer(c_int64_t) :: handle
    logical :: saved, forgiving, declined
    forgiving=.false.
    if (present(tolerant)) forgiving=tolerant
    handle=0
    if (forgiving) then
      if (size(values)==0) return
      if (.not. is_contiguous(values)) return
    endif
    if (.not. is_contiguous(values)) error stop 'a strided array section cannot be kept on the device'
    saved=.false.
    if (present(persistent)) saved=persistent
    if (forgiving) then
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_INTEGER32,4_c_size_t,initialized,saved,origin,declined=declined)
    else
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   FORT_SCOPE_INTEGER32,4_c_size_t,initialized,saved,origin)
    endif
  end function

  ! The handles of the kept storage that shares memory with these values:
  ! none, one, or several where the array is kept part by part. Host
  ! statements that are about to use an array ask this way: only what entries
  ! keep on the device needs anything done, and the question registers
  ! nothing. An empty array holds no values. A section, or a dummy associated
  ! with part of an array, names the whole of the storage its values are
  ! kept in.
  function held(self, values) result(handles)
    class(resident_domain), intent(in) :: self
    type(*), target, intent(in) :: values(..)
    integer(c_int64_t), allocatable :: handles(:)
    allocate(handles(0))
    if (.not. self%active) return
    if (size(values)==0) return
    if (.not. is_contiguous(values)) then
      ! Where its elements stand cannot be told from its first: it may be of anything.
      handles=self%storage%handle
      return
    endif
    handles=pack(self%storage%handle,sharing(self,transfer(c_loc(values),0_c_int64_t),size(values,kind=c_int64_t)))
  end function

  ! Which of the kept storage shares memory with count elements at address.
  ! An array and what is kept of its memory hold elements of one size, so
  ! the size of an element is taken from the kept storage.
  pure function sharing(self, address, count) result(shares)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: address, count
    logical, allocatable :: shares(:)
    integer(c_int64_t) :: first, bytes
    integer :: i
    allocate(shares(size(self%storage)))
    do i=1,size(self%storage)
      first=self%storage(i)%identity
      bytes=int(self%storage(i)%element_bytes,c_int64_t)
      shares(i)=address < first+int(product(self%storage(i)%extents),c_int64_t)*bytes .and. first < address+count*bytes
    enddo
  end function

  ! Whether each of the handles names storage that the domain keeps now. A
  ! binding gives no handle for an array that cannot be kept, and binding one
  ! array makes the domain forget another that shares its memory (make_room).
  pure function kept(self, handles) result(all_kept)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    logical :: all_kept
    integer :: i
    all_kept=.false.
    if (any(handles == 0) .or. .not. allocated(self%storage)) return
    do i=1,size(handles)
      if (.not. any(self%storage%handle == handles(i))) return
    enddo
    all_kept=.true.
  end function

  ! The handles that name storage, each once: a binding gives 0 for an array that
  ! is not on the device, and two names may share one array.
  pure function distinct_handles(handles) result(found)
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable :: found(:)
    integer :: i
    allocate(found(0))
    do i=1,size(handles)
      if (handles(i)/=0 .and. .not. any(found==handles(i))) found=[found,handles(i)]
    enddo
  end function

  subroutine observe(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable, target :: bound(:)
    integer :: i
    bound=distinct_handles(handles)
    if (size(bound)==0) return
    call resident_require(fort_scope_observe_v1(self%context,c_loc(bound),size(bound,kind=c_size_t)))
    if (.not. allocated(self%mirrors)) return
    do i=1,size(self%mirrors)
      ! A field the device wrote reaches its structures through the copy.
      if (self%mirrors(i)%written .and. any(bound==self%mirrors(i)%handle)) &
        call copy_field(self%mirrors(i),.false.)
    enddo
  end subroutine

  ! Bring one field of an array of derived type back into its structures and
  ! keep its device copy. first is the address of the field in the first
  ! element, count the number of elements. A field that is not bound is
  ! already current on the host. The array may be known to the domain as part
  ! of another, or parts of it may be: every copy that holds values of these
  ! elements comes back.
  subroutine observe_field(self, first, count)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: first
    integer, intent(in) :: count
    integer(c_int64_t), allocatable :: handles(:)
    integer(c_intptr_t) :: address
    integer :: i
    if (.not. allocated(self%mirrors) .or. count < 1) return
    address=transfer(first,address)
    allocate(handles(0))
    do i=1,size(self%mirrors)
      associate (kept => self%mirrors(i))
        ! The same field stands a whole number of elements away.
        if (kept%first <= address+int(count-1,c_intptr_t)*int(kept%stride,c_intptr_t) &
            .and. address <= kept%first+int((kept%count-1)*kept%stride,c_intptr_t)) then
          if (modulo(kept%first-address,int(kept%stride,c_intptr_t)) == 0) handles=[handles,kept%handle]
        endif
      end associate
    enddo
    if (size(handles) > 0) call self%observe(handles)
  end subroutine

  ! A field is kept as it is bound: from its first element, for a number of
  ! elements. Where a binding takes values of which the domain keeps a copy in
  ! another way (the field of a part of the array, or of an array that this
  ! is a part of), that copy goes back into its structures and is forgotten,
  ! as make_room does for arrays: two copies of one value would go apart.
  subroutine forget_fields(self, first, stride, count, bytes, origin)
    class(resident_domain), intent(inout) :: self
    integer(c_intptr_t), intent(in) :: first
    integer(c_size_t), intent(in) :: stride, count, bytes
    character(*), optional, intent(in) :: origin
    logical, allocatable :: shares(:)
    integer(c_intptr_t) :: apart
    character(len=96) :: place
    integer :: i
    allocate(shares(size(self%mirrors)))
    do i=1,size(self%mirrors)
      associate (kept => self%mirrors(i))
        shares(i)=first < kept%first+int((kept%count-1)*kept%stride+kept%bytes,c_intptr_t) &
                  .and. kept%first < first+int((count-1)*stride+bytes,c_intptr_t)
        if (shares(i) .and. kept%stride == stride) then
          ! Elements of one size: the fields share values where they meet inside an element.
          apart=modulo(first-kept%first,int(stride,c_intptr_t))
          shares(i)=apart < int(kept%bytes,c_intptr_t) .or. int(stride,c_intptr_t)-apart < int(bytes,c_intptr_t)
        endif
      end associate
    enddo
    if (.not. any(shares)) return
    place='unknown'
    if (present(origin)) place=origin
    if (.not. allocated(self%declined_origins)) allocate(self%declined_origins(0))
    if (.not. any(self%declined_origins == place)) then
      ! Two places that bind one field in two ways pay for its way to the host and back each time one
      ! follows the other: say so once.
      self%declined_origins=[self%declined_origins,place]
      write(error_unit,'(a,a,a)') 'Resident field is kept on the device anew as it is bound at ',trim(place), &
        '; what was kept of its values in another way came back to the host.'
    endif
    do i=1,size(shares)
      if (.not. shares(i)) cycle
      call self%observe([self%mirrors(i)%handle])
      call resident_require(fort_scope_unregister(self%context,self%mirrors(i)%handle))
      self%storage=pack(self%storage,self%storage%handle /= self%mirrors(i)%handle)
      if (associated(self%mirrors(i)%integers)) deallocate(self%mirrors(i)%integers)
      if (associated(self%mirrors(i)%singles)) deallocate(self%mirrors(i)%singles)
      if (associated(self%mirrors(i)%doubles)) deallocate(self%mirrors(i)%doubles)
    enddo
    self%mirrors=pack(self%mirrors,.not. shares)
  end subroutine

  function mirror_address(mirror) result(address)
    type(field_mirror), intent(in) :: mirror
    type(c_ptr) :: address
    select case(mirror%element_type)
    case(FORT_SCOPE_INTEGER32)
      address=c_loc(mirror%integers)
    case(FORT_SCOPE_REAL32)
      address=c_loc(mirror%singles)
    case default
      address=c_loc(mirror%doubles)
    end select
  end function

  subroutine copy_field(mirror, gather)
    type(field_mirror), intent(in) :: mirror
    logical, intent(in) :: gather
    integer(c_int8_t), pointer :: fields(:), values(:)
    integer(c_size_t) :: i
    call c_f_pointer(transfer(mirror%first,c_null_ptr),fields,[(mirror%count-1)*mirror%stride+mirror%bytes])
    call c_f_pointer(mirror_address(mirror),values,[mirror%count*mirror%bytes])
    do i=0,mirror%count-1
      if (gather) then
        values(i*mirror%bytes+1:(i+1)*mirror%bytes)=fields(i*mirror%stride+1:i*mirror%stride+mirror%bytes)
      else
        fields(i*mirror%stride+1:i*mirror%stride+mirror%bytes)=values(i*mirror%bytes+1:(i+1)*mirror%bytes)
      endif
    enddo
  end subroutine

  ! Bind one field of every element of a rank-one array of derived type.
  ! first is the address of the field in the first element, stride the size of
  ! one element in bytes. A field that is a vector has extent values in each
  ! element and is bound as an array of two axes, the vector's first. The
  ! values are copied from the structures when the field is first bound and
  ! stay bound until the next publication, or until the field is bound in
  ! another way: the handle a caller holds then names nothing (see kept).
  function bind_field(self, first, stride, count, element_type, writing, origin, extent) result(handle)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: first
    integer(c_size_t), intent(in) :: stride, count
    integer(c_int), intent(in) :: element_type
    logical, intent(in) :: writing
    character(*), optional, intent(in) :: origin
    integer(c_size_t), optional, intent(in) :: extent
    integer(c_int64_t) :: handle
    type(field_mirror) :: item
    ! The values of the field in one element, and the bytes of one value.
    integer(c_size_t) :: each, one
    ! Memory one binding may set aside while it looks for a block no registration covers.
    integer(c_size_t), parameter :: avoided_limit=1073741824_c_size_t
    integer(c_size_t) :: set_aside
    logical :: collision
    integer :: i
    if (.not. self%active) error stop 'field binding outside a storage epoch'
    each=1
    if (present(extent)) each=extent
    if (count==0 .or. each==0 .or. .not. c_associated(first)) error stop 'invalid or empty resident field'
    select case(element_type)
    case(FORT_SCOPE_INTEGER32, FORT_SCOPE_REAL32)
      one=4
    case(FORT_SCOPE_REAL64)
      one=8
    case default
      error stop 'unsupported resident field type'
    end select
    if (.not. allocated(self%mirrors)) allocate(self%mirrors(0))
    item%first=transfer(first,item%first)
    do i=1,size(self%mirrors)
      if (self%mirrors(i)%first/=item%first) cycle
      ! Bound in another way than before: see forget_fields.
      if (self%mirrors(i)%stride/=stride .or. self%mirrors(i)%count/=count .or. &
          self%mirrors(i)%element_type/=element_type .or. self%mirrors(i)%bytes/=one*each) cycle
      self%mirrors(i)%written=self%mirrors(i)%written .or. writing
      handle=self%mirrors(i)%handle
      return
    enddo
    call forget_fields(self,item%first,stride,count,one*each,origin)
    item%stride=stride; item%count=count; item%element_type=element_type; item%written=writing
    item%bytes=one*each
    if (stride<item%bytes) error stop 'invalid resident field stride'
    set_aside=0
    do
      select case(element_type)
      case(FORT_SCOPE_INTEGER32)
        allocate(item%integers(count*each))
      case(FORT_SCOPE_REAL32)
        allocate(item%singles(count*each))
      case default
        allocate(item%doubles(count*each))
      end select
      call copy_field(item,.true.)
      if (present(extent)) then
        item%handle=self%register_storage(mirror_address(item),[each,count],[1_c_int64_t,1_c_int64_t], &
                                          element_type,one,.true.,.false.,origin,collision)
      else
        item%handle=self%register_storage(mirror_address(item),[count],[1_c_int64_t],element_type,one, &
                                          .true.,.false.,origin,collision)
      endif
      if (.not. collision) exit
      ! The allocator returned memory that is still registered for an array its
      ! owner has freed. The copy is the domain's own, so it can live anywhere:
      ! keep this block out of circulation and take another.
      if (.not. allocated(self%avoided)) allocate(self%avoided(0))
      if (size(self%avoided)==0) then
        call report_overlap(self,transfer(mirror_address(item),0_c_int64_t),count*item%bytes,origin)
        write(error_unit,'(a)') '  The field copy takes other memory; the registration above outlived its array.'
      endif
      self%avoided=[self%avoided,item]
      nullify(item%integers,item%singles,item%doubles)
      set_aside=set_aside+count*item%bytes
      if (set_aside>avoided_limit) error stop 'no host memory free of stale registrations for a resident field'
    enddo
    self%mirrors=[self%mirrors,item]
    handle=item%handle
  end function

  subroutine host_begin(self, handle, access)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handle
    type(fort_scope_access), intent(in) :: access
    integer :: i
    self%stamp=self%stamp+1
    if (allocated(self%storage)) then
      do i=1,size(self%storage)
        if (self%storage(i)%handle==handle) self%storage(i)%touched=self%stamp
      enddo
    endif
    if (allocated(self%mirrors)) then
      do i=1,size(self%mirrors)
        if (self%mirrors(i)%handle==handle) self%mirrors(i)%touched=self%stamp
      enddo
    endif
    call resident_require(fort_scope_host_begin(self%context,handle,access))
  end subroutine

  ! The stamp at which host code may last have changed the values of these
  ! arrays: that of the last publication, or of the last host access to one of
  ! them. An array the domain does not know may have changed at any time.
  function changed(self, handles) result(latest)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t) :: latest
    integer :: i, k
    logical :: known
    latest=self%published
    do k=1,size(handles)
      known=.false.
      if (allocated(self%storage)) then
        do i=1,size(self%storage)
          if (self%storage(i)%handle/=handles(k)) cycle
          latest=max(latest,self%storage(i)%touched)
          known=.true.
        enddo
      endif
      if (allocated(self%mirrors)) then
        do i=1,size(self%mirrors)
          if (self%mirrors(i)%handle/=handles(k)) cycle
          latest=max(latest,self%mirrors(i)%touched)
          known=.true.
        enddo
      endif
      if (.not. known) then
        latest=self%stamp
        return
      endif
    enddo
  end function

  subroutine host_end(self, handle)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handle
    call resident_require(fort_scope_host_end(self%context,handle))
  end subroutine

  ! Host statements are about to read and change these arrays anywhere: bring
  ! their values back and take the device copies as outdated once host_done
  ! has been called for the same arrays.
  subroutine host_modify(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable :: bound(:)
    type(fort_scope_access) :: access
    integer :: i
    access%flags=ior(FORT_SCOPE_READ_ALL,FORT_SCOPE_WRITE_ALL)
    bound=distinct_handles(handles)
    do i=1,size(bound)
      call self%host_begin(bound(i),access)
    enddo
  end subroutine

  subroutine host_done(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable :: bound(:)
    integer :: i
    bound=distinct_handles(handles)
    do i=size(bound),1,-1
      call self%host_end(bound(i))
    enddo
  end subroutine

  subroutine release_real32(self, values)
    class(resident_domain), intent(inout) :: self
    real(c_float), target, intent(in) :: values(..)
    if (.not. self%active) return
    if (size(values)==0) return
    call retire_storage(self,transfer(c_loc(values),0_c_int64_t),size(values,kind=c_int64_t))
  end subroutine

  subroutine release_real64(self, values)
    class(resident_domain), intent(inout) :: self
    real(c_double), target, intent(in) :: values(..)
    if (.not. self%active) return
    if (size(values)==0) return
    call retire_storage(self,transfer(c_loc(values),0_c_int64_t),size(values,kind=c_int64_t))
  end subroutine

  subroutine release_integer32(self, values)
    class(resident_domain), intent(inout) :: self
    integer(c_int32_t), target, intent(in) :: values(..)
    if (.not. self%active) return
    if (size(values)==0) return
    call retire_storage(self,transfer(c_loc(values),0_c_int64_t),size(values,kind=c_int64_t))
  end subroutine

  subroutine retire_storage(self, address, count)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: address, count
    logical, allocatable :: shares(:)
    integer :: i
    ! The owner proves the values dead (temporary storage, not a publication): retire waits for queued
    ! users without downloading the dead result. What is kept of parts of the array goes with it.
    shares=sharing(self,address,count)
    if (any(shares .and. self%storage%persistent)) error stop 'persistent storage retired through a borrowed view'
    do i=1,size(shares)
      if (shares(i)) call resident_require(fort_scope_retire_v1(self%context,self%storage(i)%handle))
    enddo
    self%storage=pack(self%storage,.not. shares)
  end subroutine

  subroutine acquire_work_real32_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(3),upper(3)
    real(c_float), pointer, contiguous, intent(out) :: values(:,:,:)
    type(work_real32_3_slot) :: slot
    integer :: i
    if (.not.self%active.or.site==0) error stop 'workspace outside a checked epoch'
    if (any(upper<lower)) error stop 'empty workspace must be skipped by its reached caller'
    if (.not.allocated(self%work3_f32)) allocate(self%work3_f32(0))
    do i=1,size(self%work3_f32)
      if (self%work3_f32(i)%site/=site) cycle
      if (any(lbound(self%work3_f32(i)%values)/=lower).or.any(ubound(self%work3_f32(i)%values)/=upper)) cycle
      ! Another call that is still under way, of a recursive procedure, has this one.
      if (self%work3_f32(i)%borrowed) cycle
      ! An earlier invocation may still read this allocation on the device. Its
      ! values are dead; they stay until this invocation's writes replace them
      ! in queue order, so that reusing a slot does not submit the queue.
      call resident_require(fort_scope_recycle_v1(self%context,self%work3_f32(i)%handle))
      self%work3_f32(i)%borrowed=.true.
      values=>self%work3_f32(i)%values
      return
    enddo
    slot%site=site
    allocate(slot%values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    slot%handle=self%bind_real32(slot%values,lower,.false.,persistent=.true.)
    slot%borrowed=.true.
    self%work3_f32=[self%work3_f32,slot]
    values=>slot%values
  end subroutine

  subroutine release_work_real32_3(self,site,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    real(c_float), pointer, contiguous, intent(inout) :: values(:,:,:)
    integer :: i
    if (.not.self%active.or..not.associated(values).or..not.allocated(self%work3_f32)) &
      error stop 'invalid compiler workspace release'
    do i=1,size(self%work3_f32)
      if (self%work3_f32(i)%site/=site) cycle
      if (.not.associated(values,self%work3_f32(i)%values)) cycle
      if (.not.self%work3_f32(i)%borrowed) error stop 'compiler workspace released twice'
      self%work3_f32(i)%borrowed=.false.
      nullify(values)
      return
    enddo
    error stop 'foreign compiler workspace release'
  end subroutine

  subroutine acquire_work_real64_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(3),upper(3)
    real(c_double), pointer, contiguous, intent(out) :: values(:,:,:)
    type(work_real64_3_slot) :: slot
    integer :: i
    if (.not.self%active.or.site==0) error stop 'workspace outside a checked epoch'
    if (any(upper<lower)) error stop 'empty workspace must be skipped by its reached caller'
    if (.not.allocated(self%work3)) allocate(self%work3(0))
    do i=1,size(self%work3)
      if (self%work3(i)%site/=site) cycle
      if (any(lbound(self%work3(i)%values)/=lower).or.any(ubound(self%work3(i)%values)/=upper)) cycle
      if (self%work3(i)%borrowed) cycle
      ! An earlier invocation may still read this allocation on the device. Its
      ! values are dead; they stay until this invocation's writes replace them
      ! in queue order, so that reusing a slot does not submit the queue.
      call resident_require(fort_scope_recycle_v1(self%context,self%work3(i)%handle))
      self%work3(i)%borrowed=.true.
      values=>self%work3(i)%values
      return
    enddo
    slot%site=site
    allocate(slot%values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    slot%handle=self%bind_real64(slot%values,lower,.false.,persistent=.true.)
    slot%borrowed=.true.
    self%work3=[self%work3,slot]
    values=>slot%values
  end subroutine

  subroutine release_work_real64_3(self,site,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    real(c_double), pointer, contiguous, intent(inout) :: values(:,:,:)
    integer :: i
    if (.not.self%active.or..not.associated(values).or..not.allocated(self%work3)) &
      error stop 'invalid compiler workspace release'
    do i=1,size(self%work3)
      if (self%work3(i)%site/=site) cycle
      if (.not.associated(values,self%work3(i)%values)) cycle
      if (.not.self%work3(i)%borrowed) error stop 'compiler workspace released twice'
      self%work3(i)%borrowed=.false.
      nullify(values)
      return
    enddo
    error stop 'foreign compiler workspace release'
  end subroutine

  ! A temporary array of a procedure, in place of its ALLOCATE: storage that
  ! stays from one call to the next while values are kept on the device, so
  ! that a call neither allocates on the device nor waits for the queue when
  ! it is through, and an ordinary allocation otherwise. site names the place
  ! in the source; each shape asked for there has storage of its own.
  subroutine work_real32_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(3),upper(3)
    real(c_float), pointer, contiguous, intent(out) :: values(:,:,:)
    if (self%active .and. all(upper>=lower)) then
      call self%acquire_work_real32_3(site,lower,upper,values)
    else
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    endif
  end subroutine

  ! In place of the DEALLOCATE of such an array: lent storage goes back to
  ! the domain with its values dead, anything else is deallocated.
  subroutine work_done_real32_3(self,values)
    class(resident_domain), intent(inout) :: self
    real(c_float), pointer, contiguous, intent(inout) :: values(:,:,:)
    integer :: i
    if (allocated(self%work3_f32)) then
      do i=1,size(self%work3_f32)
        if (.not.associated(values,self%work3_f32(i)%values)) cycle
        self%work3_f32(i)%borrowed=.false.
        nullify(values)
        return
      enddo
    endif
    deallocate(values)
  end subroutine

  ! A temporary array of a procedure, in place of its ALLOCATE: storage that
  ! stays from one call to the next while values are kept on the device, so
  ! that a call neither allocates on the device nor waits for the queue when
  ! it is through, and an ordinary allocation otherwise. site names the place
  ! in the source; each shape asked for there has storage of its own.
  subroutine work_real64_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(3),upper(3)
    real(c_double), pointer, contiguous, intent(out) :: values(:,:,:)
    if (self%active .and. all(upper>=lower)) then
      call self%acquire_work_real64_3(site,lower,upper,values)
    else
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    endif
  end subroutine

  ! In place of the DEALLOCATE of such an array: lent storage goes back to
  ! the domain with its values dead, anything else is deallocated.
  subroutine work_done_real64_3(self,values)
    class(resident_domain), intent(inout) :: self
    real(c_double), pointer, contiguous, intent(inout) :: values(:,:,:)
    integer :: i
    if (allocated(self%work3)) then
      do i=1,size(self%work3)
        if (.not.associated(values,self%work3(i)%values)) cycle
        self%work3(i)%borrowed=.false.
        nullify(values)
        return
      enddo
    endif
    deallocate(values)
  end subroutine

  ! The same for a temporary INTEGER array, such as the ones and zeros a LOGICAL work array is kept as.
  subroutine work_integer32_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(3),upper(3)
    integer(c_int), pointer, contiguous, intent(out) :: values(:,:,:)
    type(work_integer32_3_slot) :: slot
    integer :: i
    if (.not.(self%active .and. all(upper>=lower))) then
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
      return
    endif
    if (site==0) error stop 'workspace outside a checked epoch'
    if (.not.allocated(self%work3_i32)) allocate(self%work3_i32(0))
    do i=1,size(self%work3_i32)
      if (self%work3_i32(i)%site/=site) cycle
      if (any(lbound(self%work3_i32(i)%values)/=lower).or.any(ubound(self%work3_i32(i)%values)/=upper)) cycle
      ! Another call that is still under way, of a recursive procedure, has this one.
      if (self%work3_i32(i)%borrowed) cycle
      ! Its values are dead; they stay until this invocation's writes replace them in queue order.
      call resident_require(fort_scope_recycle_v1(self%context,self%work3_i32(i)%handle))
      self%work3_i32(i)%borrowed=.true.
      values=>self%work3_i32(i)%values
      return
    enddo
    slot%site=site
    allocate(slot%values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    slot%handle=self%bind_integer32(slot%values,lower,.false.,persistent=.true.)
    slot%borrowed=.true.
    self%work3_i32=[self%work3_i32,slot]
    values=>slot%values
  end subroutine

  subroutine work_done_integer32_3(self,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int), pointer, contiguous, intent(inout) :: values(:,:,:)
    integer :: i
    if (allocated(self%work3_i32)) then
      do i=1,size(self%work3_i32)
        if (.not.associated(values,self%work3_i32(i)%values)) cycle
        self%work3_i32(i)%borrowed=.false.
        nullify(values)
        return
      enddo
    endif
    deallocate(values)
  end subroutine

  subroutine publish(self)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), allocatable :: handles(:)
    integer :: i
    if (.not. allocated(self%storage)) return
    self%stamp=self%stamp+1
    self%published=self%stamp
    handles=pack(self%storage%handle,.not. self%storage%persistent)
    call self%observe(handles)
    do i=1,size(handles)
      call resident_require(fort_scope_unregister(self%context,handles(i)))
    enddo
    self%storage=pack(self%storage,self%storage%persistent)
    if (allocated(self%mirrors)) then
      ! The structures hold the fields again; host code may change them freely.
      call free_mirrors(self%mirrors)
    endif
    if (allocated(self%avoided)) call free_mirrors(self%avoided)
  end subroutine

  subroutine free_mirrors(mirrors)
    type(field_mirror), allocatable, intent(inout) :: mirrors(:)
    integer :: i
    do i=1,size(mirrors)
      if (associated(mirrors(i)%integers)) deallocate(mirrors(i)%integers)
      if (associated(mirrors(i)%singles)) deallocate(mirrors(i)%singles)
      if (associated(mirrors(i)%doubles)) deallocate(mirrors(i)%doubles)
    enddo
    deallocate(mirrors)
  end subroutine

  subroutine end_epoch(self)
    class(resident_domain), intent(inout) :: self
    if (allocated(self%work3_f32)) then
      if (any(self%work3_f32%borrowed)) error stop 'unmanaged return with borrowed workspace'
    endif
    if (allocated(self%work3)) then
      if (any(self%work3%borrowed)) error stop 'unmanaged return with borrowed workspace'
    endif
    call self%publish()
    self%active=.false.
    ! However the epoch ends, the stays that it was for are over.
    self%stays=0
    !$ if (self%outer_threads > 0) call omp_set_num_threads(self%outer_threads)
    self%outer_threads = 0
  end subroutine

  subroutine close(self)
    class(resident_domain), intent(inout) :: self
    integer :: i
    if (self%domain == 0) return
    call self%end_epoch()
    if (allocated(self%hooks)) then
      call resident_require(fort_scope_wait(self%context))
      do i=1,size(self%hooks)
        call self%hooks(i)%run(self)
      enddo
      deallocate(self%hooks)
    endif
    if (allocated(self%work3_f32)) then
      do i=1,size(self%work3_f32)
        call resident_require(fort_scope_discard_v1(self%context,self%work3_f32(i)%handle))
      enddo
    endif
    if (allocated(self%work3)) then
      do i=1,size(self%work3)
        ! Private work values are dead, including any pending final writes.
        ! Domain close then waits for their queued users before freeing storage.
        call resident_require(fort_scope_discard_v1(self%context,self%work3(i)%handle))
      enddo
    endif
    call resident_require(fort_scope_close(self%context))
    call resident_require(fort_scope_domain_close_v1(self%domain))
    if (allocated(self%work3_f32)) then
      do i=1,size(self%work3_f32)
        deallocate(self%work3_f32(i)%values)
      enddo
      deallocate(self%work3_f32)
    endif
    if (allocated(self%work3)) then
      do i=1,size(self%work3)
        deallocate(self%work3(i)%values)
      enddo
      deallocate(self%work3)
    endif
    self%context=0; self%domain=0
    if (allocated(self%storage)) deallocate(self%storage)
  end subroutine
end module
