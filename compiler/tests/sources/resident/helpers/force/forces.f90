module forces
use law, only: wall_stress => stress, speed
implicit none
contains
subroutine force(f, u)
real(8), intent(inout) :: f(:)
real(8), intent(in) :: u(:,:)
real(8) :: s, t(3)
integer :: m
!$omp parallel do private(m, s, t)
do m = 1, size(f)
  s = 0
  t = 0
  call wall_stress(u(1:3,m), s, tangent = t)
  f(m) = s + t(1) + speed(u(1:3,m))
end do
!$omp end parallel do
end subroutine
end module
