! The poisson-solver library's device solver for an application whose arrays a residency domain keeps
! on the device: one call in place of the host's solve. The solver is made for the grid of the arrays
! it is first given, lives on the domain's device within the domain's budget, and goes when the domain
! closes or the grid changes.
module device_poisson
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fort_scoped_memory
  use fort_resident_domain, only: resident_domain, resident_require
  use poisson_solver_device
  implicit none
  private
  public :: device_poisson_solve

  type :: solver_state
    type(c_ptr) :: solver = c_null_ptr
    type(poisson_solver_config_v1) :: config
    integer(c_int64_t) :: lease = 0
    integer(c_size_t) :: workspace = 0
    integer(c_int32_t) :: ghosts(3,2) = 0
  end type
  type(solver_state), save, target :: state

  ! phi gets the solution for the right-hand side rhs in its interior. Around the grid of the solve,
  ! phi has two more layers on each side and rhs one; lengths are the grid's, boundaries the solver's
  ! conditions on the six faces, order the order of the discretization.
  interface device_poisson_solve
    module procedure solve_real32, solve_real64
  end interface

  interface
    function cudaGetDevice(device) bind(C, name='cudaGetDevice') result(status)
      import :: c_int
      integer(c_int), intent(out) :: device
      integer(c_int) :: status
    end function
    function cudaSetDevice(device) bind(C, name='cudaSetDevice') result(status)
      import :: c_int
      integer(c_int), value :: device
      integer(c_int) :: status
    end function
  end interface
contains
  subroutine solve_real32(domain, phi, rhs, lengths, boundaries, order)
    class(resident_domain), intent(inout) :: domain
    real(c_float), contiguous, target, intent(inout) :: phi(:,:,:)
    real(c_float), contiguous, target, intent(in) :: rhs(:,:,:)
    real(c_double), intent(in) :: lengths(3)
    integer, intent(in) :: boundaries(6), order
    call solve(domain, domain%bind(phi, lbound(phi), .true., origin='device_poisson::phi'), &
               domain%bind(rhs, lbound(rhs), .true., origin='device_poisson::rhs'), &
               shape(phi) - 4, lengths, boundaries, order, FORT_SCOPE_REAL32, c_sizeof(1._c_float))
  end subroutine

  subroutine solve_real64(domain, phi, rhs, lengths, boundaries, order)
    class(resident_domain), intent(inout) :: domain
    real(c_double), contiguous, target, intent(inout) :: phi(:,:,:)
    real(c_double), contiguous, target, intent(in) :: rhs(:,:,:)
    real(c_double), intent(in) :: lengths(3)
    integer, intent(in) :: boundaries(6), order
    call solve(domain, domain%bind(phi, lbound(phi), .true., origin='device_poisson::phi'), &
               domain%bind(rhs, lbound(rhs), .true., origin='device_poisson::rhs'), &
               shape(phi) - 4, lengths, boundaries, order, FORT_SCOPE_REAL64, c_sizeof(1._c_double))
  end subroutine

  subroutine solve(domain, phi, rhs, sizes, lengths, boundaries, order, element_type, element_bytes)
    class(resident_domain), intent(inout) :: domain
    integer(c_int64_t), intent(in) :: phi, rhs
    integer, intent(in) :: sizes(3), boundaries(6), order
    real(c_double), intent(in) :: lengths(3)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    type(poisson_solver_config_v1) :: wanted
    integer(c_size_t), target :: lower(3,2), upper(3,2)
    type(fort_scope_section), target :: interior(2)
    type(fort_scope_external_binding_v1), target :: bindings(2)
    type(fort_scope_external_call_v1) :: call
    type(fort_scope_external_report_v1) :: report
    integer :: k
    wanted%sizes = sizes; wanted%lengths = lengths; wanted%boundary_conditions = boundaries
    wanted%approximation = order; wanted%flags = merge(1, 0, element_type == FORT_SCOPE_REAL32)
    if (c_associated(state%solver)) then
      if (any(wanted%sizes /= state%config%sizes) .or. any(wanted%lengths /= state%config%lengths) .or. &
          any(wanted%boundary_conditions /= state%config%boundary_conditions) .or. &
          wanted%approximation /= state%config%approximation .or. wanted%flags /= state%config%flags) &
        call retire(domain)
    endif
    if (.not. c_associated(state%solver)) call make(domain, wanted)
    ! The solver writes the interior of phi, all of it, and reads the interior of rhs.
    state%ghosts(:,1) = 2; state%ghosts(:,2) = 1
    do k = 1, 2
      lower(:,k) = state%ghosts(:,k); upper(:,k) = sizes + state%ghosts(:,k)
      interior(k)%lower = c_loc(lower(1,k)); interior(k)%upper = c_loc(upper(1,k))
      bindings(k)%element_type = element_type; bindings(k)%rank = 3; bindings(k)%element_bytes = element_bytes
    enddo
    bindings(1)%buffer = phi; bindings(2)%buffer = rhs
    bindings(1)%access%write_count = 1; bindings(1)%access%writes = c_loc(interior(1))
    bindings(1)%access%overwrite_count = 1; bindings(1)%access%overwrites = c_loc(interior(1))
    bindings(2)%access%read_count = 1; bindings(2)%access%reads = c_loc(interior(2))
    call%bindings = c_loc(bindings); call%binding_count = 2
    call%workspace_lease = state%lease; call%workspace_bytes = state%workspace
    call resident_require(fort_scope_external_execute_v1(domain%context, call, c_funloc(work), c_loc(state), report))
  end subroutine

  ! The runtime calls this with the arrays where they are on the device and the stream of its work.
  function work(user, views, count, stream, started) bind(C) result(status)
    type(c_ptr), value :: user, stream
    integer(c_size_t), value :: count
    type(fort_scope_external_view_v1), intent(in) :: views(count)
    integer(c_int), intent(out) :: started
    integer(c_int) :: status
    type(solver_state), pointer :: this
    started = 0
    call c_f_pointer(user, this)
    status = told(poisson_solver_execute_device_v1(this%solver, views(1)%device, views(1)%bytes, views(2)%device, &
                                                   views(2)%bytes, this%ghosts(:,1), this%ghosts(:,2), stream, started))
  end function

  ! The solver's workspace counts against the domain's budget: all that is unclaimed is reserved for the
  ! solver to size itself in, and what it then keeps stays claimed.
  subroutine make(domain, wanted)
    class(resident_domain), intent(inout) :: domain
    type(poisson_solver_config_v1), intent(in) :: wanted
    type(poisson_solver_workspace_v1) :: kept
    integer(c_int) :: device, before
    state%config = wanted
    state%config%device_budget_bytes = int(domain%unclaimed(), c_int64_t)
    call resident_require(fort_scope_domain_workspace_reserve_v1( &
        domain%domain, int(state%config%device_budget_bytes, c_size_t), state%lease))
    call resident_require(fort_scope_domain_device_get_v1(domain%domain, device))
    call on_device(device, before)
    call resident_require(told(poisson_solver_create_v1(state%config, state%solver)))
    call resident_require(told(poisson_solver_workspace_query_v1(state%solver, kept)))
    call on_device(before, device)
    state%workspace = int(kept%persistent_device_bytes + kept%execution_extra_bytes, c_size_t)
    call resident_require(fort_scope_domain_workspace_resize_v1(domain%domain, state%lease, state%workspace))
    call domain%at_close(retire)
  end subroutine

  ! The solver waits for its last solve before it frees its workspace.
  subroutine retire(domain)
    class(resident_domain), intent(inout) :: domain
    integer(c_int) :: device, before
    if (.not. c_associated(state%solver)) return
    call resident_require(fort_scope_domain_device_get_v1(domain%domain, device))
    call on_device(device, before)
    call resident_require(told(poisson_solver_destroy_v1(state%solver)))
    call on_device(before, device)
    call resident_require(fort_scope_domain_workspace_release_v1(domain%domain, state%lease))
    state%solver = c_null_ptr; state%lease = 0; state%workspace = 0
  end subroutine

  subroutine on_device(device, before)
    integer(c_int), intent(in) :: device
    integer(c_int), intent(out) :: before
    if (cudaGetDevice(before) /= 0) error stop 'device_poisson: no CUDA device'
    if (before /= device) then
      if (cudaSetDevice(device) /= 0) error stop 'device_poisson: the CUDA device cannot be selected'
    endif
  end subroutine

  ! The runtime's status for a status of the solver, with the solver's words for a failure.
  function told(solver_status) result(status)
    integer(c_int), intent(in) :: solver_status
    integer(c_int) :: status
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: message
    integer :: length
    status = FORT_SCOPE_OK
    if (solver_status == poisson_solver_ok) return
    status = merge(FORT_SCOPE_RESOURCE, FORT_SCOPE_EXECUTION, solver_status == poisson_solver_resource)
    if (solver_status == poisson_solver_argument .or. solver_status == poisson_solver_unsupported) &
      status = FORT_SCOPE_ARGUMENT
    message = poisson_solver_last_error_v1()
    if (.not. c_associated(message)) return
    call c_f_pointer(message, text, [512])
    length = 0
    do while (length < 511)
      if (text(length+1) == c_null_char) exit
      length = length + 1
    enddo
    write(error_unit, '(a,512a1)') 'Poisson solver: ', text(:length)
  end function
end module
