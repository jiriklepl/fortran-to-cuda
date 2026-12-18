"""
A table whose elements each have a list of points: the sources of the list
tests.
"""

from textwrap import dedent

# Each element of table points at an array that also has a name of its own, at a
# part of one, at an empty one or at every other element of one.
# step is host code between the entries: it changes and reads the arrays by
# their names, and through a pointer that is no element of a table.
LISTS = dedent("""\
    module lists
    implicit none
    type point
      integer :: zk = 0
      real(8) :: ustar = 0
      real(8) :: pad(5) = 0
    end type
    type container
      type(point), pointer :: points(:) => null()
    end type
    type(point), allocatable, target :: lower(:), upper(:), inner(:), none(:)
    type(container) :: table(3, 2)
    type(container) :: box
    contains
    subroutine step(u, by, total)
    real(8), contiguous, intent(inout) :: u(:,:)
    real(8), intent(in) :: by
    real(8), intent(out) :: total
    call relax(2d0)
    call shift(by)
    lower(2)%ustar = lower(2)%ustar + by
    inner(1)%ustar = inner(1)%ustar + by
    total = mean()
    total = total + upper(3)%ustar
    box%points(2)%ustar = box%points(2)%ustar + 4 * by
    call gather(u)
    end subroutine
    subroutine relax(scale)
    real(8), intent(in) :: scale
    integer :: k
    do k = 1, size(lower)
      lower(k)%ustar = scale * lower(k)%ustar
    end do
    do k = 1, size(upper)
      upper(k)%ustar = scale * upper(k)%ustar + 1
    end do
    end subroutine
    subroutine shift(by)
    real(8), intent(in) :: by
    integer :: i, k
    do i = 1, 3
      do k = 1, size(table(i,2)%points)
        table(i,2)%points(k)%ustar = table(i,2)%points(k)%ustar + by
      end do
    end do
    end subroutine
    real(8) function mean() result(res)
    integer :: i, j, k, n
    res = 0
    n = 0
    if (any(lower%zk == 1)) then
    !$omp parallel reduction(+:res,n)
    do j = 1, 2
      do i = 1, 3
        !$omp do private(k) schedule(guided,5)
        do k = 1, size(table(i,j)%points)
          if (table(i,j)%points(k)%zk == 1) then
            res = res + table(i,j)%points(k)%ustar
            n = n + 1
          end if
        end do
        !$omp end do nowait
      end do
    end do
    !$omp end parallel
    end if
    res = res / max(n, 1)
    end function
    subroutine gather(u)
    real(8), contiguous, intent(inout) :: u(:,:)
    integer :: i, k
    do i = 1, 3
      do k = 1, size(table(i,1)%points)
        u(k, i) = u(k, i) + table(i,1)%points(k)%ustar
      end do
    end do
    end subroutine
    end module
    """)

MAIN = dedent("""\
    program listing
    use lists
    implicit none
    real(8) :: u(8, 3), total
    integer :: k, n
    allocate(lower(8), upper(6), inner(4), none(0))
    do k = 1, 8
      lower(k)%zk = mod(k, 2)
      lower(k)%ustar = k
    end do
    do k = 1, 6
      upper(k)%zk = 1
      upper(k)%ustar = 10 * k
    end do
    do k = 1, 4
      inner(k)%zk = mod(k + 1, 2)
      inner(k)%ustar = 100 * k
    end do
    table(1,1)%points => lower
    table(2,1)%points => upper
    table(3,1)%points => inner
    table(1,2)%points => upper(2:5)
    table(2,2)%points => none
    table(3,2)%points => lower(1:7:2)
    box%points => inner
    u = 0
    !$fort enter
    do n = 1, 3
      call step(u, 0.5d0 * n, total)
      print '(es24.16)', total
    end do
    !$fort leave
    print '(es24.16)', sum(u), sum(lower%ustar), sum(upper%ustar), sum(inner%ustar)
    !$fort close
    end program
    """)
