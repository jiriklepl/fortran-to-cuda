"""
Arrays that one object of derived type holds as allocatable components: the
sources of their tests.
"""

from textwrap import dedent

# The sums of a field over its planes go into the arrays of one object.
# A running mean takes them through a procedure bound to its type, which is
# handed the object; a function is handed the object too and cannot be looked
# into; and a list of runs holds objects of the same type.
PROFILING = dedent("""\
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
    """)

PROCEDURES = ("profiling::step", "profiling::planes")

MAIN = dedent("""\
    program profiled
    use profiling
    implicit none
    real(8), allocatable :: u(:,:,:), w(:,:,:)
    integer :: i, j, k, step_number
    nx = 16
    ny = 12
    nz = 10
    allocate(u(nx,ny,nz), w(nx,ny,nz), current%energy(nz), current%flux(nz), mean%energy(nz), runs(2))
    allocate(runs(1)%profs%flux(nz), runs(1)%profs%energy(nz))
    current%energy = 0
    current%flux = 0
    mean%energy = 0
    runs(1)%profs%flux = 0
    runs(1)%profs%energy = 0
    do k = 1, nz
    do j = 1, ny
    do i = 1, nx
    u(i,j,k) = 0.125d0 * mod(i + 2 * j + 3 * k, 5)
    w(i,j,k) = 0.25d0 * mod(i * j + k, 3)
    end do
    end do
    end do
    !$fort enter
    do step_number = 1, 4
    call step(u, w, 0.125d0)
    end do
    !$fort leave
    print '(a,*(1x,f0.9))', 'energy', current%energy
    print '(a,*(1x,f0.9))', 'flux', current%flux
    print '(a,*(1x,f0.9))', 'mean', mean%energy
    print '(a,2(1x,f0.9))', 'more', largest, runs(1)%profs%flux(1)
    !$fort close
    end program
    """)
