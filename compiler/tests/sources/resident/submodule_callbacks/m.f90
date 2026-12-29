module m
  use iso_c_binding
  implicit none
  integer :: w(64), seen
  interface
    module subroutine register()
    end subroutine
    subroutine ext_set(p) bind(c, name="save_callback")
      use iso_c_binding
      type(c_funptr), value :: p
    end subroutine
    subroutine ext_run() bind(c, name="finish")
    end subroutine
  end interface
contains
  subroutine note() bind(c)
    seen = w(1)
  end subroutine
  subroutine fill(a,n)
    integer :: n, a(n), i
    do i=1,n
      a(i)=2+i
    end do
  end subroutine
  subroutine step(total)
    integer :: total
    call fill(w,64)
    call ext_run()
    total = seen
  end subroutine
end module
