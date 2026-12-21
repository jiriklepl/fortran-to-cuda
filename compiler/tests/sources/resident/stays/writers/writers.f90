module writers
use iso_c_binding
implicit none
type, abstract :: writer
  integer :: every = 1, written = 0
  real(8), allocatable :: times(:)
contains
  procedure :: save => writer_save
  procedure(filling), deferred :: fill
  procedure(saving), deferred :: dosave
end type
abstract interface
  subroutine filling(this, field)
    import :: writer
    class(writer), intent(inout) :: this
    real(8), intent(in) :: field(:)
  end subroutine
  subroutine saving(this)
    import :: writer
    class(writer), target, intent(inout) :: this
  end subroutine
end interface
type, extends(writer) :: sums
  real(4), allocatable :: buffer(:)
contains
  procedure :: fill => sums_fill
  procedure :: dosave => sums_dosave
end type
! Writes through its parent's writer, and names no array of its own.
type, extends(sums) :: echoes
contains
  procedure :: dosave => echoes_dosave
end type
type(sums), allocatable :: outputs(:)
real(8), allocatable :: u(:)
type(c_funptr) :: handler = c_null_funptr
contains
subroutine append(series, k, value)
real(8), allocatable, intent(inout) :: series(:)
integer, intent(in) :: k
real(8), intent(in) :: value
real(8), allocatable :: grown(:)
if (k > ubound(series, 1)) then
  allocate(grown(2 * k))
  grown(1:size(series)) = series
  call move_alloc(grown, series)
end if
series(k) = value
end subroutine
subroutine writer_save(this, field, step)
class(writer), target, intent(inout) :: this
real(8), intent(in) :: field(:)
integer, intent(in) :: step
integer :: due
due = this%written
do while ((due + 1) * this%every <= step)
  due = due + 1
end do
if (due > this%written) then
  this%written = due
  if (.not. allocated(this%times)) allocate(this%times(1))
  call append(this%times, due, real(step, 8))
  call this%fill(field)
  call this%dosave()
end if
end subroutine
subroutine sums_fill(this, field)
class(sums), intent(inout) :: this
real(8), intent(in) :: field(:)
this%buffer = real(field, 4)
end subroutine
subroutine sums_dosave(this)
class(sums), target, intent(inout) :: this
select type (it => this)
type is (sums)
  call write_sums(c_loc(it))
end select
end subroutine
subroutine echoes_dosave(this)
class(echoes), target, intent(inout) :: this
associate (it => this%sums)
  call write_sums(c_loc(it))
end associate
end subroutine
recursive subroutine write_sums(pointer) bind(C)
type(c_ptr), value :: pointer
type(sums), pointer :: this
call c_f_pointer(pointer, this)
this%times(this%written) = -this%times(this%written)
print '(i4,2es16.8)', this%written, this%times(this%written), sum(this%buffer)
end subroutine
subroutine start_writers()
handler = c_funloc(write_sums)
end subroutine
subroutine save_all(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(outputs)
  call outputs(i)%save(u, step)
end do
end subroutine
subroutine advance(step)
integer, intent(in) :: step
integer :: i
do i = 1, size(u)
  u(i) = 0.5d0 * u(i) + 1
end do
call save_all(step)
end subroutine
end module
