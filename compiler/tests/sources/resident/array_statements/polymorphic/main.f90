program main
  use work
  implicit none
  integer :: w(2) = [1,2]
  real :: v(2) = [4.,5.]
  type(base) :: c(2) = [base(6),base(7)]
  type(child) :: d(2) = [child(8,9),child(10,11)]
  !$fort enter
  call step(w,v,c,d)
  !$fort leave
  !$fort close
end program
