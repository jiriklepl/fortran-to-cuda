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

# ``read_f`` is an entry that reads the **Element field** ``points%left``.
# ``add_a`` writes ``va`` through the **Index array** ``xis``: its call makes an
# **Index check** and keeps the answer.
WALLS = dedent("""\
    module walls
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
    """)

# Host statements between two calls of an entry.
# Natively ``w(5)`` is 8.0 after statements that set ``points(5)%left`` to 8.
# After ones that set ``xis(5)`` to ``xis(4)``, points 4 and 5 both add to
# ``va(8)``: ``va(8), va(10)`` are 3.0 and 1.0.
HOST_WRITES = dedent("""\
    program host_writes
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
    {statements}
    call {entry}()
    !$fort leave
    print '(a, 2f8.1)', 'w(4), w(5): ', w(4), w(5)
    print '(a, 2f8.1)', 'va(8), va(10): ', va(8), va(10)
    !$fort close
    end program
    """)

ENTRIES = ("walls::read_f", "walls::add_a")


class HostStatement(NamedTuple):
    """
    Host statements between two calls of an entry, the one of them that
    changes bound data, and what the program needs for them.
    """

    # The statements, one to a line.
    statements: str

    # The statement that changes bound data.
    change: str

    entry: str = "read_f"
    declarations: str = ""
    module: str = WALLS


def write_single(statement: str, entry: str = "read_f") -> HostStatement:
    """Write a ``HostStatement`` of one statement."""
    return HostStatement(statement, statement, entry)


# Host statements that set ``points(5)%left`` in a routine they call.
REACHING = {
    "call": write_single("call set_field()"),
    "function reference": write_single("k = bump_field()"),
}

# Host statements that set ``points(5)%left`` through the whole field.
FIELD_WRITES = {
    "actual argument": write_single("call set_dummy(points%left)"),
    "where": write_single("where (points%left == 11) points%left = 8"),
    "assignment": write_single(
        "points%left = merge(8, points%left, points%left == 11)"
    ),
}

# Host statements that set ``points(5)%left`` through an associate name.
ASSOCIATED_FIELDS = {
    "element": HostStatement(
        dedent("""\
            associate (p => points(5))
            p%left = 8
            end associate"""),
        "p%left = 8",
    ),
    "field": HostStatement(
        dedent("""\
            associate (q => points%left)
            q(5) = 8
            end associate"""),
        "q(5) = 8",
    ),
    "section of a field": HostStatement(
        dedent("""\
            associate (q => points(3:7)%left)
            q(3) = 8
            end associate"""),
        "q(3) = 8",
    ),
    "element of an associate name": HostStatement(
        dedent("""\
            associate (p => points)
            associate (r => p(5))
            r%left = 8
            end associate
            end associate"""),
        "r%left = 8",
    ),
}

# Host statements that set ``xis(5)`` to ``xis(4)`` through an associate name.
ASSOCIATED_INDICES = {
    "array": HostStatement(
        dedent("""\
            associate (q => xis)
            q(5) = q(4)
            end associate"""),
        "q(5) = q(4)",
        "add_a",
    ),
    "section": HostStatement(
        dedent("""\
            associate (q => xis(2:6))
            q(4) = q(3)
            end associate"""),
        "q(4) = q(3)",
        "add_a",
    ),
}

# An associate name that a variable has too: in the construct ``xis`` names
# ``va``.
NAMESAKE = HostStatement(
    dedent("""\
        associate (xis => va)
        xis(1) = 3
        end associate"""),
    "xis(1) = 3",
    "add_a",
)

# Inside the construct ``xis`` names ``va``, not the array that ``q`` is a
# section of.
HIDING = HostStatement(
    dedent("""\
        associate (q => xis(2:6), xis => va)
        q(4) = q(3)
        end associate"""),
    "q(4) = q(3)",
    "add_a",
)

# Host statements that run ``set_xis`` or ``take``, which set ``xis(5)`` to
# ``xis(4)``, through a pointer at a routine or a defined assignment.
UNNAMED_CALLS = {
    "pointer at a routine": HostStatement(
        dedent("""\
            pp => set_xis
            call pp()"""),
        "call pp()",
        "add_a",
        "procedure(set_xis), pointer :: pp => null()",
    ),
    "defined assignment": HostStatement(
        "b = 3", "b = 3", "add_a", "type(box) :: b"
    ),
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
    "bound to the type": HostStatement(
        "tb = 3", "tb = 3", "add_a", "type(tbox) :: tb", ASSIGNING
    ),
    "of an extending type": HostStatement(
        "bb = 3", "bb = 3", "add_a", "type(bigbox) :: bb", ASSIGNING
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
# 8, through a pointer.
POINTERS = {
    "element of an index array": HostStatement(
        dedent("""\
            ip => xis(5)
            ip = xis(4)"""),
        "ip = xis(4)",
        "add_a",
        "integer, pointer :: ip => null()",
        TARGETS,
    ),
    "element of an array of points": HostStatement(
        dedent("""\
            pt => points(5)
            pt%left = 8"""),
        "pt%left = 8",
        "read_f",
        "type(point), pointer :: pt => null()",
        TARGETS,
    ),
    "value of a field": HostStatement(
        dedent("""\
            ip => points(5)%left
            ip = 8"""),
        "ip = 8",
        "read_f",
        "integer, pointer :: ip => null()",
        TARGETS,
    ),
    "array at a field": HostStatement(
        dedent("""\
            fp => points%left
            fp(5) = 8"""),
        "fp(5) = 8",
        "read_f",
        "integer, pointer :: fp(:) => null()",
        TARGETS,
    ),
}

# ``tweak`` sets ``xis(5)`` to ``xis(4)`` through a pointer of its own, and
# ``holder`` has a pointer component.
POINTING = TARGETS.replace(
    "type box",
    dedent("""\
        type holder
          integer, pointer :: a(:) => null()
        end type
        type box"""),
).replace(
    "end module",
    dedent("""\
        subroutine tweak()
          integer, pointer :: p(:) => null()
          p => xis
          p(5) = p(4)
        end subroutine
        subroutine nudge(h)
          type(holder), intent(inout) :: h
          h%a(5) = h%a(4)
        end subroutine
        end module"""),
)

# Writes through pointers that host code cannot name, or cannot ask where they
# point: every value comes back.
UNASKED_POINTERS = {
    "of a called routine": HostStatement(
        "call tweak()", "call tweak()", "add_a", module=POINTING
    ),
    "handed to a called routine": HostStatement(
        dedent("""\
            hp%a => xis
            call nudge(hp)"""),
        "call nudge(hp)",
        "add_a",
        "type(holder) :: hp",
        POINTING,
    ),
    "component": HostStatement(
        dedent("""\
            hp%a => xis
            hp%a(5) = hp%a(4)"""),
        "hp%a(5) = hp%a(4)",
        "add_a",
        "type(holder) :: hp",
        POINTING,
    ),
    "without status": HostStatement(
        dedent("""\
            up => xis
            up(5) = up(4)"""),
        "up(5) = up(4)",
        "add_a",
        "integer, pointer :: up(:)",
        POINTING,
    ),
}

# A pointer at characters, which no entry keeps.
CHARACTERS = HostStatement(
    dedent('''\
        allocate(cq)
        cq = "abc"'''),
    'cq = "abc"',
    "add_a",
    "character(len=5), pointer :: cq => null()",
)

# Every host statement above that sets ``points(5)%left`` or ``xis(5)``.
CHANGES = {
    f"{group}: {name}": host
    for group, hosts in {
        "reaching": REACHING,
        "field": FIELD_WRITES,
        "associate": {**ASSOCIATED_FIELDS, **ASSOCIATED_INDICES},
        "unnamed": {**UNNAMED_CALLS, **ASSIGNMENTS},
        "pointer": {**POINTERS, **UNASKED_POINTERS},
    }.items()
    for name, host in hosts.items()
}

# A function of another module reads an element field that an entry changes,
# under a USE of its own, in a host loop of a selected routine: the PRINT keeps
# the loop on the host.
GASES = dedent("""\
    module gases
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
    """)

# Natively each ``w(i)`` is 2 + 3 + 4.
BUOYANT = dedent("""\
    program buoyant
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
    """)

BUOYANT_ENTRIES = ("forces::bump", "forces::buoyancy")


# ``shift`` stays on the host: it writes ``lefts`` through the pointer ``lp``.
# The entry ``fill`` reads ``lefts``.
POINTED = dedent("""\
    module walls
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
    """)

# Natively each call of ``fill`` adds ``lefts(i)`` to ``v(2 * i)``: first
# ``2 * i + 4``, then ``2 * i + 7``.
# The sum is 2000013000000.
SHIFTING = dedent("""\
    program shifting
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
    """)

SHIFTING_ENTRIES = ("walls::shift", "walls::fill")


# ``shift`` is an entry that writes the field ``left`` of the points it is
# handed.
# ``fill`` stays on the host, for a read of ``v`` that the write of another
# iteration may meet: it reads the field by the name of the array.
HANDED = dedent("""\
    module walls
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
    """)

# Natively the first call of ``fill`` sets ``v(2 * i)`` to ``2 * i + 5``, and
# the second to ``2 * i + 8``; the other cells keep their numbers.
# The sum is 2000041000136.
HANDING = dedent("""\
    program handing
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
    """)

HANDED_ENTRIES = ("walls::shift", "walls::fill")


def write_host_writes(host: HostStatement) -> str:
    """Write the program with the statements of ``host``."""
    return HOST_WRITES.format(
        declarations=host.declarations,
        entry=host.entry,
        statements=host.statements,
    )


def write_taken(name: str) -> str:
    """Write the call that has the host take ``name`` from the domain."""
    return dedent(f"""\
        if (fort_host1) call resident%host_takes([ &
                  resident%held({name})])""")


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


def prepare_host_writes(tmp_path, host: HostStatement) -> str:
    """
    Prepare the program of ``host``, and find what the preparation writes
    right before the statement that changes bound data.

    That is all between it and the line before it, without that line.
    """
    text = prepare_program(
        tmp_path, host.module, write_host_writes(host), ENTRIES
    )
    lines = host.statements.splitlines()
    place = lines.index(host.change)
    before = lines[place - 1] if place else f"call {host.entry}()"
    start = text.index(f"\n{before}\n", text.index(f"\ncall {host.entry}()\n"))
    start += len(before) + 1
    return text[start : text.index(f"\n{host.change}\n", start)]


@pytest.mark.parametrize(
    "host",
    [*REACHING.values(), *FIELD_WRITES.values()],
    ids=[*REACHING, *FIELD_WRITES],
)
def test_change_of_field_takes_its_elements(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)

    # The domain forgets its copy of the field.
    assert "call resident%host_objects(.true., c_loc(points)" in access


@pytest.mark.parametrize(
    "host", ASSOCIATED_FIELDS.values(), ids=list(ASSOCIATED_FIELDS)
)
def test_change_through_associate_name_of_field_takes_its_elements(
    tmp_path, host
):
    access = prepare_host_writes(tmp_path, host)

    # The access stands in the construct, and names the array as the selector
    # does.
    assert "fort_host1 = allocated(points)" in access
    assert "call resident%host_objects(.true., c_loc(points)" in access


def test_associate_name_of_array_asks_whether_array_exists(tmp_path):
    access = prepare_host_writes(tmp_path, ASSOCIATED_INDICES["array"])

    # An associate name is not allocatable: whether the array that it stands
    # for is there is asked.
    assert "fort_host1 = allocated(xis)" in access
    assert write_taken("q") in access


def test_associate_name_of_section_takes_array(tmp_path):
    access = prepare_host_writes(tmp_path, ASSOCIATED_INDICES["section"])
    assert "fort_host1 = allocated(xis)" in access
    assert write_taken("xis") in access


def test_associate_name_stands_for_selector_over_namesake(tmp_path):
    access = prepare_host_writes(tmp_path, NAMESAKE)
    assert "fort_host1 = allocated(va)" in access
    assert "allocated(xis)" not in access


def test_associate_name_of_hidden_array_publishes(tmp_path):
    access = prepare_host_writes(tmp_path, HIDING)
    assert "call resident%publish()" in access
    assert "xis" not in access


def test_call_through_pointer_at_routine_publishes(tmp_path):
    access = prepare_host_writes(
        tmp_path, UNNAMED_CALLS["pointer at a routine"]
    )

    # The routine cannot be told: every value comes back, and the domain lets
    # go of its copies.
    assert "call resident%publish()" in access


@pytest.mark.parametrize(
    "host",
    [UNNAMED_CALLS["defined assignment"], *ASSIGNMENTS.values()],
    ids=["interface", *ASSIGNMENTS],
)
def test_defined_assignment_takes_what_its_routine_sets(tmp_path, host):
    assert write_taken("xis") in prepare_host_writes(tmp_path, host)


def test_assignment_of_other_type_runs_no_routine(tmp_path):
    # ``take`` assigns an integer to a box, not to a cell of ``va``.
    access = prepare_host_writes(tmp_path, write_single("va(1) = 3", "add_a"))
    assert "xis" not in access


@pytest.mark.parametrize("host", POINTERS.values(), ids=list(POINTERS))
def test_change_through_pointer_takes_what_it_points_at(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)

    # Whether the domain keeps what the pointer points at is asked where the
    # statement writes through it: an array, or the copy of a field.
    assert "fort_host1 = associated(" in access
    assert "call resident%host_objects(.true." in access


@pytest.mark.parametrize(
    "host", UNASKED_POINTERS.values(), ids=list(UNASKED_POINTERS)
)
def test_write_through_pointer_that_cannot_be_asked_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "call resident%publish()" in access
    assert "associated(" not in access


def test_subscript_of_associated_pointer_is_read(tmp_path):
    # ``va`` is what ``add_a`` writes.
    host = HostStatement(
        "hs(nint(va(2)))%a => xis",
        "hs(nint(va(2)))%a => xis",
        "add_a",
        "type(holder) :: hs(3)",
        POINTING,
    )
    assert "resident%held(va)" in prepare_host_writes(tmp_path, host)


def test_pointer_that_no_assignment_associates_gets_no_access(tmp_path):
    # ``ap`` points at storage of its own: no entry keeps it.
    host = HostStatement(
        dedent("""\
            allocate(ap(10))
            ap(1) = 0"""),
        "ap(1) = 0",
        "add_a",
        "integer, pointer :: ap(:) => null()",
    )
    assert "resident" not in prepare_host_writes(tmp_path, host)


def test_pointer_at_characters_gets_no_access(tmp_path):
    assert "resident" not in prepare_host_writes(tmp_path, CHARACTERS)


def test_host_loop_writing_through_pointer_takes_target(tmp_path):
    prepare_program(tmp_path, POINTED, SHIFTING, SHIFTING_ENTRIES)
    text = (tmp_path / "prepared/sources/module.f90").read_text()
    shift = text[text.index("subroutine shift") : text.index("subroutine fill")]

    # Whether the domain keeps what the pointer points at is asked where the
    # loop runs.
    before = shift[: shift.index("do i = 1, size(lp)")]
    assert "fort_host1 = associated(lp)" in before
    assert write_taken("lp") in before


def test_host_loop_reading_field_of_handed_array_observes_it(tmp_path):
    prepare_program(tmp_path, HANDED, HANDING, HANDED_ENTRIES)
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
