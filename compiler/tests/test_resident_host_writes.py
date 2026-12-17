"""
A host statement that may change data that entries keep on the device
announces it in its **Host access**: the device's copy, and the kept answer of
an **Index check**, see the change.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_fortran

# ``read_f`` is an entry that reads the element field ``points%left``.
# ``add_a`` writes through the index values ``xis``: its call checks that they
# differ, and keeps the answer.
WALLS = """module walls
implicit none
type point
  integer :: xi, left
end type
type box
  integer :: held = 0
end type
type(point), allocatable :: points(:)
integer, allocatable :: xis(:)
real(8), allocatable :: va(:), w(:)
interface assignment(=)
  module procedure take
end interface
contains
subroutine read_f()
  integer :: i
  do i = 1, size(points)
    w(i) = dble(points(i)%left)
  end do
end subroutine
subroutine add_a()
  integer :: i
  do i = 1, size(xis)
    va(xis(i)) = va(xis(i)) + 1.0d0
  end do
end subroutine
subroutine set_field()
  points(5)%left = 8
end subroutine
integer function bump_field()
  points(5)%left = 8
  bump_field = 1
end function
subroutine set_dummy(a)
  integer, intent(inout) :: a(:)
  a(5) = 8
end subroutine
subroutine set_xis()
  xis(5) = xis(4)
end subroutine
subroutine take(to, from)
  type(box), intent(out) :: to
  integer, intent(in) :: from
  to%held = from
  xis(5) = xis(4)
end subroutine
end module
"""

# A host statement between two calls of an entry.
# Natively ``w(5)`` is 8.0 after a statement that sets ``points(5)%left``.
# After one that sets ``xis(5)`` to ``xis(4)``, points 4 and 5 both add to
# ``va(8)``: ``va(8), va(10)`` are 3.0 and 1.0.
HOST_WRITES = """program host_writes
use walls
implicit none
integer :: k, n
{declarations}
n = 1000
allocate(points(n), xis(n), va(2 * n + 8), w(n))
xis = [(2 * k, k = 1, n)]
points = [(point(2 * k, 2 * k + 1), k = 1, n)]
va = 0
w = 0
!$fort enter
call {entry}()
{statement}
call {entry}()
!$fort leave
print '(a, 2f8.1)', 'w(4), w(5): ', w(4), w(5)
print '(a, 2f8.1)', 'va(8), va(10): ', va(8), va(10)
!$fort close
end program
"""

ENTRIES = ("walls::read_f", "walls::add_a")

# Host statements that set the field ``points(5)%left`` in a routine they call.
REACHING = {
    "call": "call set_field()",
    "function reference": "k = bump_field()",
}

# Host statements that set ``points(5)%left`` through the whole field.
FIELD_WRITES = {
    "actual argument": "call set_dummy(points%left)",
    "where": "where (points%left == 11) points%left = 8",
    "assignment": "points%left = merge(8, points%left, points%left == 11)",
}

# Host statements that set ``points(5)%left`` through an associate name.
ASSOCIATED_FIELDS = {
    "element": "associate (p => points(5))\np%left = 8\nend associate",
    "field": "associate (q => points%left)\nq(5) = 8\nend associate",
    "section of a field": (
        "associate (q => points(3:7)%left)\nq(3) = 8\nend associate"
    ),
    "element of an associate name": (
        "associate (p => points)\nassociate (r => p(5))\nr%left = 8\n"
        "end associate\nend associate"
    ),
}

# Host statements that set ``xis(5)`` to ``xis(4)`` through an associate name.
ASSOCIATED_INDICES = {
    "array": "associate (q => xis)\nq(5) = q(4)\nend associate",
    "section": "associate (q => xis(2:6))\nq(4) = q(3)\nend associate",
}


class HostStatement(NamedTuple):
    """
    A host statement, the entry it stands between two calls of, and the
    declarations that the program needs for it.
    """

    statement: str
    entry: str = "read_f"
    declarations: str = ""


# Host statements that run ``set_xis`` or ``take``, which set ``xis(5)`` to
# ``xis(4)``, through a procedure pointer or a defined assignment.
UNNAMED_CALLS = {
    "procedure pointer": HostStatement(
        "pp => set_xis\ncall pp()",
        "add_a",
        "procedure(set_xis), pointer :: pp => null()",
    ),
    "defined assignment": HostStatement("b = 3", "add_a", "type(box) :: b"),
}

# ``bigbox`` extends ``box``, which ``take`` takes as ``class(box)``.
# ``tbox`` binds ``take_bound`` to ``assignment(=)``.
# Both set ``xis(5)`` to ``xis(4)``.
ASSIGNING = (
    WALLS.replace(
        "type(point), allocatable",
        dedent("""\
            type, extends(box) :: bigbox
              integer :: more = 0
            end type
            type tbox
              integer :: held = 0
            contains
              procedure :: take_bound
              generic :: assignment(=) => take_bound
            end type
            type(point), allocatable"""),
    )
    .replace("type(box), intent(out) :: to", "class(box), intent(inout) :: to")
    .replace(
        "end module",
        dedent("""\
            subroutine take_bound(to, from)
              class(tbox), intent(inout) :: to
              integer, intent(in) :: from
              to%held = from
              xis(5) = xis(4)
            end subroutine
            end module"""),
    )
)

# Defined assignments that the routines of ``ASSIGNING`` run.
ASSIGNMENTS = {
    "bound to the type": HostStatement("tb = 3", "add_a", "type(tbox) :: tb"),
    "of an extending type": HostStatement(
        "bb = 3", "add_a", "type(bigbox) :: bb"
    ),
}

# The arrays of ``WALLS`` as targets of pointers.
TARGETS = WALLS.replace(
    "type(point), allocatable :: points(:)",
    "type(point), allocatable, target :: points(:)",
).replace(
    "integer, allocatable :: xis(:)", "integer, allocatable, target :: xis(:)"
)

# Host statements that set ``xis(5)`` to ``xis(4)``, or ``points(5)%left`` to
# 8, through a scalar pointer.
SCALAR_POINTERS = {
    "element of an index array": HostStatement(
        "ip => xis(5)\nip = xis(4)", "add_a", "integer, pointer :: ip"
    ),
    "element of an array of points": HostStatement(
        "pt => points(5)\npt%left = 8", "read_f", "type(point), pointer :: pt"
    ),
    "value of a field": HostStatement(
        "ip => points(5)%left\nip = 8", "read_f", "integer, pointer :: ip"
    ),
}

# A function of another module reads an element field that an entry changes,
# under a USE of its own, in a host loop of a selected routine: the PRINT keeps
# the loop on the host.
GASES = """module gases
implicit none
type gas
  integer :: id
  real(8) :: eps
end type
type(gas), allocatable :: species(:)
end module

module mix
implicit none
contains
function theta(s) result(r)
  use gases
  real(8), intent(in) :: s
  real(8) :: r
  integer :: n
  r = 0
  do n = 1, size(species)
    r = r + species(n)%eps * s
  end do
end function
end module

module forces
implicit none
real(8), allocatable :: w(:), scalar(:)
contains
subroutine bump()
  use gases
  integer :: n
  do n = 1, size(species)
    species(n)%eps = species(n)%eps + 1
  end do
end subroutine
subroutine buoyancy()
  use mix, only: theta
  integer :: i
  do i = 1, size(w)
    w(i) = w(i) + theta(scalar(i))
    if (w(i) < 0) print *, 'negative'
  end do
end subroutine
end module
"""

# Natively each ``w(i)`` is 2 + 3 + 4.
BUOYANT = """program buoyant
use gases
use forces
implicit none
integer :: n
allocate(species(3), w(4), scalar(4))
do n = 1, 3
  species(n)%id = n
  species(n)%eps = n
end do
w = 0
scalar = 1
!$fort enter
call bump()
call buoyancy()
!$fort leave
print '(4f6.2)', w
!$fort close
end program
"""

BUOYANT_ENTRIES = ("forces::bump", "forces::buoyancy")


# ``shift`` stays on the host: it writes ``lefts`` through the pointer ``lp``.
# The entry ``fill`` reads ``lefts``.
POINTED = """module walls
implicit none
integer, allocatable :: xis(:)
real(8), allocatable :: v(:)
integer, allocatable, target :: lefts(:)
integer, pointer :: lp(:) => null()
contains
subroutine shift()
  integer :: i
  do i = 1, size(lp)
    lp(i) = lp(i) + 3
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(xis)
    v(xis(i)) = v(xis(i)) + lefts(i)
  end do
end subroutine
end module
"""

# Natively each call of ``fill`` adds ``lefts(i)`` to ``v(2 * i)``: first
# ``2 * i + 4``, then ``2 * i + 7``.
# The sum is 2000013000000.
SHIFTING = """program shifting
use walls
implicit none
integer :: k, n
n = 1000000
allocate(xis(n), v(2 * n + 8), lefts(n))
xis = [(2 * k, k = 1, n)]
lefts = [(2 * k + 1, k = 1, n)]
v = 0
lp => lefts
!$fort enter
call shift()
call fill()
call shift()
call fill()
!$fort leave
print '(a, i0)', 'sum: ', nint(sum(v), 8)
!$fort close
end program
"""

SHIFTING_ENTRIES = ("walls::shift", "walls::fill")


# ``shift`` is an entry that writes the field ``left`` of the points it is
# handed. ``fill`` stays on the host, for a read of ``v`` that the write of
# another iteration may meet: it reads the field by the name of the array.
HANDED = """module walls
implicit none
type point
  integer :: xi, left
end type
type(point), allocatable :: points(:)
real(8), allocatable :: v(:)
contains
subroutine shift(pts)
  type(point), intent(inout) :: pts(:)
  integer :: i
  do i = 1, size(pts)
    pts(i)%left = pts(i)%left + 3
  end do
end subroutine
subroutine fill()
  integer :: i
  do i = 1, size(points)
    v(points(i)%xi) = v(points(i)%left) + 1.0d0
  end do
end subroutine
end module
"""

# Natively the first call of ``fill`` sets ``v(2 * i)`` to ``2 * i + 5``, and
# the second to ``2 * i + 8``; the other cells keep their numbers.
# The sum is 2000041000136.
HANDING = """program handing
use walls
implicit none
integer :: k, n
n = 1000000
allocate(points(n), v(2 * n + 16))
points = [(point(2 * k, 2 * k + 1), k = 1, n)]
v = [(dble(k), k = 1, 2 * n + 16)]
!$fort enter
call shift(points)
call fill()
call shift(points)
call fill()
!$fort leave
print '(a, i0)', 'sum: ', nint(sum(v), 8)
!$fort close
end program
"""


def write_host_writes(statement, entry="read_f", declarations=""):
    """Write the program with ``statement`` between two calls of ``entry``."""
    return HOST_WRITES.format(
        declarations=declarations, entry=entry, statement=statement
    )


def write_host_statement(host: HostStatement) -> str:
    """Write the program around a ``HostStatement``."""
    return write_host_writes(host.statement, host.entry, host.declarations)


def prepare_program(tmp_path, module_text, program_text, routines):
    """
    Prepare a module and a program with ``routines`` selected.

    Returns the program as the preparation writes it.
    """
    module, program = tmp_path / "module.f90", tmp_path / "program.f90"
    module.write_text(module_text)
    program.write_text(program_text)
    prepare(
        ResidentProject((module, program), Selection(routines)),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    return (tmp_path / "prepared/sources/program.f90").read_text()


def find_access(text, statement, entry="read_f"):
    """
    Find what the preparation writes between the first call of ``entry`` and
    ``statement``.
    """
    start = text.index(f"\ncall {entry}()\n")
    return text[start : text.index(f"\n{statement}\n", start)]


@pytest.mark.parametrize("statement", REACHING.values(), ids=list(REACHING))
def test_statement_reaching_routine_that_sets_field_takes_its_elements(
    tmp_path, statement
):
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement), ENTRIES
    )

    # The domain forgets its copy of the field.
    assert "call resident%host_objects(.true., c_loc(points)" in find_access(
        text, statement
    )


@pytest.mark.parametrize(
    "statement", FIELD_WRITES.values(), ids=list(FIELD_WRITES)
)
def test_statement_setting_whole_field_takes_its_elements(tmp_path, statement):
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement), ENTRIES
    )
    assert "call resident%host_objects(.true., c_loc(points)" in find_access(
        text, statement
    )


@pytest.mark.parametrize(
    "statement", ASSOCIATED_FIELDS.values(), ids=list(ASSOCIATED_FIELDS)
)
def test_statement_setting_field_through_associate_name_takes_its_elements(
    tmp_path, statement
):
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement), ENTRIES
    )

    # The access stands in the construct, and names the array as the selector
    # does.
    assignment = statement.splitlines()[-2]
    inside = find_access(text, assignment).rsplit("\nassociate ", 1)[1]
    assert "fort_host1 = allocated(points)" in inside
    assert "call resident%host_objects(.true., c_loc(points)" in inside


def test_statement_through_associate_name_of_array_asks_for_array(tmp_path):
    statement = ASSOCIATED_INDICES["array"]
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), ENTRIES
    )
    inside = find_access(text, "q(5) = q(4)", "add_a").rsplit(
        "\nassociate ", 1
    )[1]

    # An associate name is not allocatable: the array it stands for is asked
    # whether it is there.
    assert "fort_host1 = allocated(xis)" in inside
    assert (
        "if (fort_host1) call resident%host_takes([ &\n          resident%held(q)])"
        in inside
    )


def test_statement_through_associate_name_of_section_takes_array(tmp_path):
    statement = ASSOCIATED_INDICES["section"]
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), ENTRIES
    )
    inside = find_access(text, "q(4) = q(3)", "add_a").rsplit(
        "\nassociate ", 1
    )[1]
    assert "fort_host1 = allocated(xis)" in inside
    assert (
        "if (fort_host1) call resident%host_takes([ &\n          resident%held(xis)])"
        in inside
    )


def test_associate_name_of_variable_name_stands_for_its_selector(tmp_path):
    # In the construct ``xis`` names ``va``.
    statement = "associate (xis => va)\nxis(1) = 3\nend associate"
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), ENTRIES
    )
    inside = find_access(text, "xis(1) = 3", "add_a").rsplit("\nassociate ", 1)[
        1
    ]
    assert "fort_host1 = allocated(va)" in inside
    assert "allocated(xis)" not in inside


def test_statement_through_associate_name_of_hidden_array_publishes(tmp_path):
    # Inside the construct ``xis`` names another array: the access cannot name
    # the array that ``q`` is a section of.
    statement = (
        "associate (q => xis(2:6), xis => va)\nq(4) = q(3)\nend associate"
    )
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), ENTRIES
    )
    inside = find_access(text, "q(4) = q(3)", "add_a").rsplit(
        "\nassociate ", 1
    )[1]
    assert "call resident%publish()" in inside
    assert "xis" not in inside.split("\n", 1)[1]


def test_call_through_procedure_pointer_publishes(tmp_path):
    text = prepare_program(
        tmp_path,
        WALLS,
        write_host_statement(UNNAMED_CALLS["procedure pointer"]),
        ENTRIES,
    )

    # The routine cannot be told: every value comes back, and the domain lets
    # go of its copies.
    assert "call resident%publish()" in find_access(text, "call pp()", "add_a")


def test_defined_assignment_takes_what_its_routine_sets(tmp_path):
    statement = UNNAMED_CALLS["defined assignment"].statement
    text = prepare_program(
        tmp_path,
        WALLS,
        write_host_statement(UNNAMED_CALLS["defined assignment"]),
        ENTRIES,
    )
    assert (
        "if (fort_host1) call resident%host_takes([ &\n          resident%held(xis)])"
        in find_access(text, statement, "add_a")
    )


@pytest.mark.parametrize(
    "assignment", ASSIGNMENTS.values(), ids=list(ASSIGNMENTS)
)
def test_defined_assignment_of_derived_type_takes_what_it_sets(
    tmp_path, assignment
):
    text = prepare_program(
        tmp_path, ASSIGNING, write_host_statement(assignment), ENTRIES
    )
    assert (
        "if (fort_host1) call resident%host_takes([ &\n          resident%held(xis)])"
        in find_access(text, assignment.statement, "add_a")
    )


@pytest.mark.parametrize(
    "pointed", SCALAR_POINTERS.values(), ids=list(SCALAR_POINTERS)
)
def test_write_through_scalar_pointer_takes_what_it_points_at(
    tmp_path, pointed
):
    text = prepare_program(
        tmp_path, TARGETS, write_host_statement(pointed), ENTRIES
    )
    association, write = pointed.statement.splitlines()
    pointer = pointed.declarations.split("::")[1].strip()
    access = find_access(text, write, pointed.entry).rsplit(association, 1)[1]

    # Whether the domain keeps what the pointer points at is asked where the
    # statement writes through it.
    assert f"associated({pointer})" in access
    assert (
        f"call resident%host_objects(.true., c_loc({pointer}), "
        f"int(storage_size({pointer})/8,c_size_t))"
    ) in access


def test_assignment_of_other_type_calls_no_routine(tmp_path):
    # ``take`` assigns an integer to a box, not to a cell of ``va``.
    statement = "va(1) = 3"
    text = prepare_program(
        tmp_path, WALLS, write_host_writes(statement, "add_a"), ENTRIES
    )
    assert (
        "xis"
        not in find_access(text, statement, "add_a").split("call add_a()", 1)[1]
    )


def test_host_loop_writing_through_pointer_takes_its_target(tmp_path):
    prepare_program(tmp_path, POINTED, SHIFTING, SHIFTING_ENTRIES)
    text = (tmp_path / "prepared/sources/module.f90").read_text()
    shift = text[text.index("subroutine shift") : text.index("subroutine fill")]

    # Whether the domain keeps what the pointer points at is asked where the
    # loop runs.
    before = shift[: shift.index("do i = 1, size(lp)")]
    assert "fort_host1 = associated(lp)" in before
    assert (
        "call resident%host_takes([ &\n          resident%held(lp)])" in before
    )


def test_host_loop_reading_field_of_handed_array_observes_it(tmp_path):
    prepare_program(tmp_path, HANDED, HANDING, SHIFTING_ENTRIES)
    text = (tmp_path / "prepared/sources/module.f90").read_text()
    fill = text[text.index("subroutine fill") :]

    # The entry binds the field as its dummy argument's: the loop asks for it
    # by where it stands in the array.
    assert (
        "call resident%observe_field(c_loc(points(lbound(points, 1))%left)"
        in fill[: fill.index("do i = 1, size(points)")]
    )


def test_host_loop_reaching_function_that_reads_field_observes_it(tmp_path):
    prepare_program(tmp_path, GASES, BUOYANT, BUOYANT_ENTRIES)
    text = (tmp_path / "prepared/sources/module.f90").read_text()
    buoyancy = text[text.index("subroutine buoyancy") :]

    # The field comes back before the loop, under the name the USE of the block
    # gives its array.
    before = buoyancy[: buoyancy.index("do i = 1, size(w)")]
    assert "use gases, only: fort_gases_species => species\n" in before
    assert (
        "call resident%observe_field(c_loc(fort_gases_species(lbound(fort_gases_species, 1))%eps)"
        in before
    )
