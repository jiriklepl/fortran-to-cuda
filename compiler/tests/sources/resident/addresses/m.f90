module m
  use iso_c_binding
  implicit none
  type frame
    real(8), allocatable :: u(:)
  end type
  type, extends(frame) :: sframe
    real(8), allocatable :: extra(:)
  end type
  type(sframe), target :: last
  logical :: waits
  interface
    integer(c_int) function pthread_create(thread, attributes, run, argument) bind(c)
      import
      integer(c_intptr_t), intent(out) :: thread
      type(c_ptr), value :: attributes, argument
      type(c_funptr), value :: run
    end function
    integer(c_int) function pthread_join(thread, result) bind(c)
      import
      integer(c_intptr_t), value :: thread
      type(c_ptr), value :: result
    end function
    integer(c_int) function usleep(microseconds) bind(c)
      import
      integer(c_int), value :: microseconds
    end function
  end interface
contains
  subroutine run(a, b, n, action)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:), b(:)
    character(*), intent(in) :: action
    call step(a, b, last, n, action)
  end subroutine
  subroutine step(a, b, d, n, action)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: a(:), b(:)
    class(sframe), target, intent(inout) :: d
    character(*), intent(in) :: action
    integer(c_intptr_t) :: thread
    integer :: i
    waits = action == 'thread'
    do i = 1, n
      d%u(i) = a(i) + 1
    end do
    call fill(d%extra, a, n)
    select case (action)
    case ('direct')
      call save(c_loc(d%frame))
    case ('guarded')
      select type (g => d)
      type is (sframe)
        call save_all(c_loc(g))
      end select
    case ('other name')
      ! The routine run passes this object as d.
      call save(c_loc(last%frame))
    case ('wrapped')
      do i = 1, 2
        call flush(d)
      end do
    case ('thread')
      associate (f => d%frame)
        if (pthread_create(thread, c_null_ptr, c_funloc(save), c_loc(f)) /= 0) error stop
      end associate
      ! The thread runs beside this Nest.
      do i = 1, n
        a(i) = a(i) + 4
      end do
      ! This one uses no element before the thread is joined.
      do i = 1, n
        if (a(i) > 1d9) a(i) = d%u(i)
      end do
      if (pthread_join(thread, c_null_ptr) /= 0) error stop
    end select
    do i = 1, n
      b(i) = d%u(i) + 2 * d%extra(i)
    end do
  end subroutine
  subroutine fill(field, a, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: field(:)
    real(8), contiguous, intent(in) :: a(:)
    integer :: i
    do i = 1, n
      field(i) = a(i) + 2
    end do
  end subroutine
  recursive subroutine save(p) bind(c)
    type(c_ptr), value :: p
    type(frame), pointer :: d
    integer(c_int) :: status
    call c_f_pointer(p, d)
    if (waits) status = usleep(100000)
    print '(2f12.2)', d%u(1), sum(d%u)
    d%u = d%u / 2
  end subroutine
  subroutine save_all(p)
    type(c_ptr), value :: p
    type(sframe), pointer :: d
    call c_f_pointer(p, d)
    print '(2f12.2)', sum(d%u), sum(d%extra)
    d%u(1) = -1
    d%extra(1) = -2
  end subroutine
  subroutine flush(d)
    class(sframe), target :: d
    call save(c_loc(d%frame))
  end subroutine
end module
