"""
A sum that only loop nests use after the nest that takes it: the sources of its
tests.
"""

from textwrap import dedent

# The mean of a field is taken, divided, shifted by a number of the host's, and
# subtracted from the field where it is not zero.
# Nothing of this needs the mean on the host; storing it as the reference does.
KEPT = dedent("""\
    module kept
    implicit none
    integer :: nx = 8, ny = 6, nz = 4
    type reference
    integer :: kind = 1
    real(8) :: value = 0.25d0
    end type
    type(reference) :: ref
    contains
    subroutine fix(pr, set_value)
    real(8), intent(inout) :: pr(:,:,:)
    logical, intent(in) :: set_value
    integer :: i, j, k
    real(8) :: mean
    mean = 0
    if (ref%kind == 1) then
    !$fort reduction(+: mean)
    do k = 1, nz
    do j = 1, ny
    do i = 1, nx
    mean = mean + pr(i,j,k)
    end do
    end do
    end do
    mean = mean / (nx*ny*nz)
    end if
    if (set_value) then
    ref%value = mean
    mean = 0
    else if (ref%kind /= 0) then
    mean = mean - ref%value
    end if
    ! The field is left as it is where there is nothing to take off.
    if (mean /= 0) then
    do k = 1, nz
    do j = 1, ny
    do i = 1, nx
    pr(i,j,k) = pr(i,j,k) - mean
    end do
    end do
    end do
    end if
    end subroutine
    subroutine grow(pr, by)
    real(8), intent(inout) :: pr(:,:,:)
    real(8), intent(in) :: by
    integer :: i, j, k
    do k = 1, nz
    do j = 1, ny
    do i = 1, nx
    pr(i,j,k) = pr(i,j,k) * by + 0.125d0 * i
    end do
    end do
    end do
    end subroutine
    end module
    """)

MAIN = dedent("""\
    program keeping
    use kept
    implicit none
    real(8), allocatable :: pr(:,:,:)
    integer :: i, j, k, step
    allocate(pr(nx, ny, nz))
    do k = 1, nz
    do j = 1, ny
    do i = 1, nx
    pr(i,j,k) = 0.5d0 * mod(i + 2*j + 3*k, 7)
    end do
    end do
    end do
    !$fort enter
    do step = 1, 3
    call grow(pr, 1.5d0)
    call fix(pr, .false.)
    end do
    call fix(pr, .true.)
    call grow(pr, 0.5d0)
    call fix(pr, .false.)
    !$fort leave
    print '(f0.6,1x,f0.6,1x,f0.6)', ref%value, sum(pr), pr(3,2,1)
    !$fort close
    end program
    """)
