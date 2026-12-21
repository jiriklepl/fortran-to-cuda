module planes
!$ use omp_lib
implicit none
type :: inlet
  real(8), allocatable :: plane(:,:), noise(:,:)
end type
type(inlet) :: g
real(8), allocatable :: f(:,:,:)
interface set
  module procedure set_2d, set_3d
end interface
contains
subroutine set_2d(to, from)
real(8), intent(out) :: to(:,:)
real(8), intent(in) :: from
integer :: j
!$omp parallel do
do j = 1, size(to, 2)
  to(:, j) = from
end do
!$omp end parallel do
end subroutine
subroutine set_3d(to, from)
real(8), intent(out) :: to(:,:,:)
real(8), intent(in) :: from
integer :: k
!$omp parallel do
do k = 1, size(to, 3)
  to(:, :, k) = from
end do
!$omp end parallel do
end subroutine
! Made for a team: each thread adds a value of its own.
subroutine generate(h)
class(inlet), intent(inout) :: h
integer :: j, tid
tid = 0
!$ tid = omp_get_thread_num()
call set(h % plane, 0d0)
! An argument whose type only the function of it tells.
call set(h % noise, exp(-0.5d0 * tid))
!$omp do
do j = 1, size(h % noise, 2)
  h % noise(:, j) = h % noise(:, j) + tid
end do
!$omp end do
end subroutine
subroutine generator_step()
!$omp parallel
call generate(g)
!$omp end parallel
end subroutine
subroutine advance()
call set(f, 1d0)
call generator_step()
end subroutine
end module
