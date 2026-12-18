"""
Arrays that a configuration does not carry, named by nests that run without
them: the sources of their tests.
"""

from textwrap import dedent

# A step warms its field only where the program was told to.
# The warming reads a dummy array, a module array that is allocated without an
# element when it is not wanted, and one that is then not allocated at all.
# The second nest names the dummy for its extent, and the third reads it
# wherever it runs.
HEAT = dedent("""\
    module heat
    implicit none
    real(8), allocatable :: extra(:,:), absent(:,:)
    logical :: warm = .false.
    contains
    subroutine step(u, t, w)
    real(8), contiguous, intent(inout) :: u(:,:), w(:,:)
    real(8), contiguous, intent(in) :: t(:,:)
    integer :: i, j
    do j = 2, size(u, 2) - 1
    do i = 2, size(u, 1) - 1
    w(i,j) = 0.25d0 * (u(i-1,j) + u(i+1,j) + u(i,j-1) + u(i,j+1))
    if (warm) w(i,j) = w(i,j) + 0.5d0 * t(i,j) + extra(i,j)
    if (warm) then
    w(i,j) = w(i,j) + absent(i,j)
    end if
    end do
    end do
    do j = 2, size(u, 2) - 1
    do i = 2, size(u, 1) - 1
    u(i,j) = w(i,j)
    end do
    end do
    end subroutine
    subroutine spread(u, t)
    real(8), contiguous, intent(inout) :: u(:,:)
    real(8), contiguous, intent(in) :: t(:,:)
    integer :: i, j
    do j = 1, size(u, 2)
    do i = 1, size(u, 1)
    if (warm) u(i,j) = u(i,j) + t(i,j) / size(t, 1)
    end do
    end do
    end subroutine
    subroutine add(u, t)
    real(8), contiguous, intent(inout) :: u(:,:)
    real(8), contiguous, intent(in) :: t(:,:)
    integer :: i, j
    do j = 1, size(t, 2)
    do i = 1, size(t, 1)
    u(i,j) = u(i,j) + 0.125d0 * t(i,j)
    end do
    end do
    end subroutine
    end module
    """)

PROCEDURES = ("heat::step", "heat::spread", "heat::add")

# Told ``warm``, the program has all three arrays; otherwise two without an
# element and one not at all.
# It runs the step alone.
MAIN = dedent("""\
    program heating
    use heat
    implicit none
    real(8), allocatable :: u(:,:), w(:,:), t(:,:)
    integer :: i, j, n, step_number
    character(8) :: mode
    call get_command_argument(1, mode)
    n = 24
    allocate(u(n,n), w(n,n))
    warm = mode == 'warm'
    if (warm) then
    allocate(t(n,n), extra(n,n), absent(n,n))
    t = 1
    extra = 0.125d0
    absent = 0.25d0
    else
    allocate(t(0,0), extra(0,0))
    end if
    do j = 1, n
    do i = 1, n
    u(i,j) = 0.125d0 * mod(i + 3 * j, 7)
    end do
    end do
    w = 0
    !$fort enter
    do step_number = 1, 5
    call step(u, t, w)
    end do
    !$fort leave
    print '(a,1x,f0.12)', 'sum', sum(u)
    !$fort close
    end program
    """)
