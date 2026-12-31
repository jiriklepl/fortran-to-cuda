module others
  use iso_c_binding, only: c_ptr
  implicit none
  real(8), allocatable :: w(:)
contains
  ! C gets another Routine of this name.
  subroutine save_p(p)
    type(c_ptr), value :: p
    print '(2f12.2)', w(1), sum(w)
    w(1) = -w(1)
  end subroutine
end module
