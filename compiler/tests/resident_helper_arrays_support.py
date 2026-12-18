"""
Procedures of a nest that are handed arrays declared with their own lower
bounds: the sources of their tests.
"""

from textwrap import dedent

# The sum over a line calls a function at every point, which hands its array on
# to a procedure that reads it.
# Both declare the array from -1; the nest has an array of the same name that
# starts at 3, and hands them another one.
GRADS = dedent("""\
    module grads
    implicit none
    contains
    pure subroutine gradient(i, j, u, g)
    integer, intent(in) :: i, j
    real(8), contiguous, intent(in) :: u(-1:,-1:)
    real(8), intent(out) :: g(2)
    g(1) = u(i+1,j) - u(i-1,j)
    g(2) = u(i,j+1) - u(i,j-1)
    end subroutine
    pure function dissipation(i, j, u) result(res)
    integer, intent(in) :: i, j
    real(8), dimension(-1:,-1:), contiguous, intent(in) :: u
    real(8) :: res, g(2)
    call gradient(i, j, u, g)
    res = g(1)**2 + g(2)**2 + u(i,j)
    end function
    subroutine sums(u, w, total, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(in) :: u(3:,3:), w(-1:,-1:)
    real(8), contiguous, intent(inout) :: total(:)
    real(8) :: s
    integer :: i, j
    do j = 1, n
    s = 0
    do i = 1, n
    s = s + dissipation(i, j, w) + u(i+3,j+3)
    end do
    total(j) = s
    end do
    end subroutine
    end module
    """)

MAIN = dedent("""\
    program graded
    use grads
    implicit none
    integer, parameter :: n = 8
    real(8) :: u(n+2,n+2), w(n+2,n+2), total(n)
    integer :: i, j
    do j = 1, n+2
    do i = 1, n+2
    u(i,j) = 0.25d0 * mod(i + 2*j, 5)
    w(i,j) = 0.125d0 * mod(3*i + j, 7)
    end do
    end do
    total = 0
    !$fort enter
    call sums(u, w, total, n)
    !$fort leave
    print '(8(1x,f0.6))', total
    !$fort close
    end program
    """)


# Two callers hand the same data to the same helper with different origins.
# The same coordinates must read different elements.
POINTS = dedent("""\
    module grads
    implicit none
    type TIBPoint
      integer :: xi, yj, zk
    end type
    type(TIBPoint), allocatable :: ScalFlIBPoints(:)
    real(8), allocatable :: Viscosity(:,:,:), Visc2(:)
    contains
    pure recursive function TIBPoint_Interpolate(IBP, U, lb) result(val)
      type(TIBPoint), intent(in) :: IBP
      integer, intent(in) :: lb
      real(8), intent(in) :: U(lb:,lb:,lb:)
      real(8) :: val
      val = U(IBP%xi, IBP%yj, IBP%zk)
    end function
    pure recursive function TIBPoint_Viscosity(IBP, V) result(val)
      type(TIBPoint), intent(in) :: IBP
      real(8), intent(in) :: V(-1:,-1:,-1:)
      real(8) :: val
      val = TIBPoint_Interpolate(IBP, V, -1)
    end function
    subroutine SubgridStresses()
      integer :: i
      do i = 1, size(ScalFlIBPoints)
        Visc2(i) = TIBPoint_Viscosity(ScalFlIBPoints(i), Viscosity) &
                 + 10 * TIBPoint_Interpolate(ScalFlIBPoints(i), Viscosity, -2)
      end do
    end subroutine
    end module
    """)

POINTS_MAIN = dedent("""\
    program graded
    use grads
    implicit none
    integer :: i
    allocate(ScalFlIBPoints(3), Visc2(3), Viscosity(4,4,4))
    ScalFlIBPoints = [TIBPoint(-1,0,1), TIBPoint(0,1,-1), TIBPoint(1,-1,0)]
    Viscosity = reshape([(real(i,8), i=1,64)], [4,4,4])
    !$fort enter
    call SubgridStresses()
    !$fort leave
    print '(3f8.1)', Visc2
    !$fort close
    end program
    """)
