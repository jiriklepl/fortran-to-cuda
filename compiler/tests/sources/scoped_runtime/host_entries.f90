! What an Entry needs to run on the host: the device copies of its arrays,
! which the reference runtime keeps in host memory.
module host_entries
  use iso_c_binding
  use fort_resident_domain, only: resident_require
  use fort_scoped_memory, only: fort_scope_access, fort_scope_layout, FORT_SCOPE_READ_ALL, FORT_SCOPE_WRITE_ALL
  use scoped_client, only: begin_access, fort_scope_device_end
  implicit none
  private
  public :: launches, open_array, read_shape, close_array

  ! How many Entries have run.
  integer :: launches = 0

  interface
    function fort_scope_layout_get(context, buffer, layout) bind(C) result(status)
      import c_int, c_int64_t, fort_scope_layout
      integer(c_int64_t), value :: context, buffer
      type(fort_scope_layout), intent(out) :: layout
      integer(c_int) :: status
    end function
  end interface
contains
  function open_array(context, buffer) result(device)
    integer(c_int64_t), intent(in) :: context, buffer
    type(c_ptr) :: device
    type(fort_scope_access) :: access
    access%flags = ior(FORT_SCOPE_READ_ALL, FORT_SCOPE_WRITE_ALL)
    call resident_require(begin_access(context, buffer, access, device))
  end function

  function read_shape(context, buffer, rank) result(extents)
    integer(c_int64_t), intent(in) :: context, buffer
    integer, intent(in) :: rank
    integer(c_size_t) :: extents(rank)
    integer(c_size_t), pointer :: known(:)
    type(fort_scope_layout) :: layout
    call resident_require(fort_scope_layout_get(context, buffer, layout))
    call c_f_pointer(layout%extents, known, [rank])
    extents = known
  end function

  subroutine close_array(context, buffer)
    integer(c_int64_t), intent(in) :: context, buffer
    call resident_require(fort_scope_device_end(context, buffer))
  end subroutine
end module
