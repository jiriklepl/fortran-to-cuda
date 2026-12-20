module profiling
implicit none
type profiles
  real(8), allocatable :: energy(:), flux(:)
end type
type(profiles) :: current
type averages
  real(8), allocatable :: energy(:)
  real(8) :: weight = 0
contains
  procedure :: add
end type
type(averages) :: mean
type run
  type(profiles) :: profs
end type
type(run), allocatable :: runs(:)
real(8) :: largest = 0
integer :: nx, ny, nz
contains
subroutine planes(u, w)
real(8), contiguous, intent(in) :: u(:,:,:), w(:,:,:)
real(8) :: s
integer :: i, j, k
!$omp parallel private(i, j, k, s)
!$omp do
do k = 1, nz
s = 0
do j = 1, ny
do i = 1, nx
s = s + u(i,j,k)**2
end do
end do
current%energy(k) = s
end do
!$omp end do
!$omp do
do k = 1, nz - 1
s = 0
do j = 1, ny
do i = 1, nx
s = s + u(i,j,k) * (w(i,j,k) + w(i,j,k+1))
end do
end do
current%flux(k) = s / 2
end do
!$omp end do
!$omp end parallel
end subroutine
subroutine step(u, w, dt)
real(8), contiguous, intent(inout) :: u(:,:,:), w(:,:,:)
real(8), intent(in) :: dt
integer :: i, j, k
do k = 1, nz
do j = 1, ny
do i = 1, nx
u(i,j,k) = u(i,j,k) + dt * w(i,j,k)
end do
end do
end do
call planes(u, w)
call mean%add(current, dt)
largest = max(largest, peak(current))
runs(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt
end subroutine
subroutine add(self, profs, weight)
class(averages), intent(inout) :: self
type(profiles), intent(in) :: profs
real(8), intent(in) :: weight
self%energy = self%energy + weight * profs%energy
self%weight = self%weight + weight
end subroutine
pure real(8) function peak(profs)
type(profiles), intent(in) :: profs
peak = maxval(profs%energy)
end function
end module
