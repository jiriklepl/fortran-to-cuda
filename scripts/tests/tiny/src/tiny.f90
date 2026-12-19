! One nest for the tests of the gate.
module Tiny
  implicit none
contains
  subroutine scale(a, n)
    integer, intent(in) :: n
    real, intent(inout) :: a(n)
    integer :: i

    !$omp parallel do
    do i = 1, n
      a(i) = 2 * a(i)
    end do
    !$omp end parallel do
  end subroutine scale
end module Tiny
