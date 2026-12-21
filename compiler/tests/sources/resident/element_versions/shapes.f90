module shapes
implicit none
type point
  integer :: xi, yj, zk
  real(8) :: dist
end type
type(point), allocatable :: points(:)
contains
pure function weighted(p, f) result(r)
  type(point), intent(in) :: p
  real(8), intent(in) :: f(:,:,:)
  real(8) :: r
  r = p%dist * sampled(p, f)
end function

pure function sampled(q, f)
  type(point), intent(in) :: q
  real(8), intent(in) :: f(:,:,:)
  real(8) :: sampled
  sampled = f(q%xi, q%yj, q%zk)
end function
end module
