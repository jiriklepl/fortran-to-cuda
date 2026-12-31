"""An extent is open where a term with a variable is left in its bounds."""

from textwrap import dedent

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.extents import Extents
from compiler.resident.named_constants import IntegerConstants
from compiler.resident.names import Modules, Names
from compiler.resident.routines import list_routines

SOURCE = dedent("""\
    module work
      implicit none
      integer, parameter :: nb = 3, dim = 1, two = 2
      integer, parameter :: levels(3) = [3, 4, 5]
      type csr
        integer, allocatable :: ia(:)
        integer :: n
      end type
    contains
    subroutine step(u, a, first, dims, k, n, m)
      real(8), intent(inout) :: u(:,:)
      type(csr), intent(in) :: a
      integer, intent(in) :: first(:), dims(3), k, n, m
    end subroutine
    end module
    """)

# The bounds of these differ by a constant, or by something not understood.
CLOSED = [
    ("1", "3"),
    ("k", "k + nb - 1"),
    ("(k - 1)*nb + 1", "k*nb"),
    ("first(k)", "first((k)) + 2"),
    ("k/nb", "k/3 + 2"),
    ("k*k", "k**two + 2"),
    ("n*k", "k*n + 2"),
    ("2*(k*n)", "2*k*n + 2"),
    ("max(k, 1)", "max(1, k) + 2"),
    ("size(u, dim=1) - 2", "size(u, 1)"),
    ("size(first) - 2", "size(first, 1)"),
    ("a%ia(k)", "a%ia(k) + nb"),
    ("1", "size(dims)"),
    ("1", "levels(2)"),
    ("1", "kind(u)"),
    ("1", "missing"),
    ("1", "n*nint(1.5)"),
]

OPEN = [
    ("1", "n"),
    ("1", "n/2"),
    ("1", "dims(1)"),
    ("1", "levels(k)"),
    ("(k - 1)*n + 1", "k*n"),
    ("(k - 1)*n + 1", "min(k*n, m)"),
    ("max(1, k - 1)", "min(n, k + 1)"),
    ("first(k)", "first(k + 1) - 1"),
    ("a%ia(k)", "a%ia(k + 1) - 1"),
    ("1", "a%n"),
    ("1", "size(u, dim=dim)"),
    ("k*(k - 1)/2 + 1", "k*(k + 1)/2"),
    ("2**(k - 1)", "2**k - 1"),
]


@pytest.fixture(name="extents", scope="module")
def read_extents():
    modules = Modules.read(SOURCE, [])
    (routine,) = list_routines(parse_fortran(SOURCE))
    return Extents(Names(routine, modules), IntegerConstants(modules.resolver))


@pytest.mark.parametrize(("first", "last"), CLOSED)
def test_equal_terms_of_bounds_cancel(extents, first, last):
    assert not extents.is_open(first, last, None)


@pytest.mark.parametrize(("first", "last"), OPEN)
def test_variable_left_in_bounds_opens_extent(extents, first, last):
    assert extents.is_open(first, last, None)


@pytest.mark.parametrize(("step", "is_open"), [("2", False), ("k", True)])
def test_step_with_variable_opens_extent(extents, step, is_open):
    assert extents.is_open("1", "nb", step) is is_open
