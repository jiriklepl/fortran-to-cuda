module saves
  use iso_c_binding, only: c_ptr
  implicit none
  real(8), allocatable :: v(:)
contains
  recursive subroutine save_p(p) bind(c, name="save_v")
    type(c_ptr), value :: p
    print '(2f12.2)', v(1), sum(v)
    v(1) = -v(1)
  end subroutine
end module
