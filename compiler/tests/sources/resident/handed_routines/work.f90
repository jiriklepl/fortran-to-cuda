module work
  use iso_c_binding, only: c_funloc, c_funptr, c_int, c_intptr_t, c_null_ptr, c_ptr
  use saves, only: save_p, v
  implicit none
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
  end interface
contains
  subroutine step(n)
    integer, intent(in) :: n
    integer(c_intptr_t) :: thread
    integer :: i
    do i = 1, n
      v(i) = v(i) + 1
    end do
    if (pthread_create(thread, c_null_ptr, c_funloc(save_p), c_null_ptr) /= 0) error stop
    if (n < 0) call save_p(c_null_ptr)
    if (pthread_join(thread, c_null_ptr) /= 0) error stop
    do i = 1, n
      v(i) = 2 * v(i)
    end do
  end subroutine
end module
