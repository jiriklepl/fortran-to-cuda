! Additional bindings for direct runtime clients in tests.
module scoped_client
  use iso_c_binding
  use fort_scoped_memory
  implicit none
  private
  public :: begin_access, fort_scope_device_end, fort_scope_gpu_enter, fort_scope_gpu_leave, fort_scope_stats_get_v2

  type, bind(C), public :: fort_scope_stats_v2
    integer(c_int32_t) :: version, reserved
    integer(c_int64_t) :: uploads, downloads, upload_bytes, download_bytes
    integer(c_int64_t) :: allocations, allocated_bytes, peak_device_bytes
    integer(c_int64_t) :: launches, waits, reconciliations
    integer(c_int64_t) :: event_records, event_queries, event_waits, stream_waits
    integer(c_int64_t) :: created_events, reused_events, independent_host_tasks
    integer(c_int64_t) :: reserve_batches, requested_resources, reuse_hits
    integer(c_int64_t) :: evictions, evicted_bytes, dirty_evictions, dirty_download_bytes, pressure_flushes
    integer(c_int64_t) :: creations, instantiations, rebuilds, graph_submissions, replays
    integer(c_int64_t) :: parameter_updates, logical_kernels, live_graphs, destructions
    integer(c_int64_t) :: accepted_tasks, queue_submissions, conflict_flushes, explicit_flushes
    integer(c_int64_t) :: pending_tasks, peak_pending_tasks, copied_argument_bytes
    integer(c_int64_t) :: direct_submissions, direct_kernels, graph_resource_fallbacks
  end type

  interface
    function fort_scope_access_begin_v1(context, binding, count, device, outputs) bind(C) result(status)
      import c_int, c_int64_t, c_size_t, c_ptr, fort_scope_plan_binding
      integer(c_int64_t), value :: context
      type(fort_scope_plan_binding), intent(in) :: binding
      integer(c_size_t), value :: count
      integer(c_int), value :: device
      type(c_ptr), value :: outputs
      integer(c_int) :: status
    end function
    function fort_scope_device_end(context, buffer) bind(C) result(status)
      import c_int, c_int64_t
      integer(c_int64_t), value :: context, buffer
      integer(c_int) :: status
    end function
    function fort_scope_gpu_enter(context, previous_device, stream) bind(C) result(status)
      import c_int, c_int64_t, c_ptr
      integer(c_int64_t), value :: context
      integer(c_int), intent(out) :: previous_device
      type(c_ptr), intent(out) :: stream
      integer(c_int) :: status
    end function
    function fort_scope_gpu_leave(context, previous_device) bind(C) result(status)
      import c_int, c_int64_t
      integer(c_int64_t), value :: context
      integer(c_int), value :: previous_device
      integer(c_int) :: status
    end function
    function fort_scope_stats_get_v2(context, stats) bind(C) result(status)
      import c_int, c_int64_t, fort_scope_stats_v2
      integer(c_int64_t), value :: context
      type(fort_scope_stats_v2), intent(out) :: stats
      integer(c_int) :: status
    end function
  end interface
contains
  integer(c_int) function begin_access(context, buffer, access, device)
    integer(c_int64_t), intent(in) :: context, buffer
    type(fort_scope_access), intent(in) :: access
    type(c_ptr), optional, target, intent(out) :: device
    type(c_ptr) :: outputs
    outputs = c_null_ptr
    if (present(device)) outputs = c_loc(device)
    begin_access = fort_scope_access_begin_v1(context, fort_scope_plan_binding(buffer, access), &
        1_c_size_t, merge(1_c_int, 0_c_int, present(device)), outputs)
  end function
end module
