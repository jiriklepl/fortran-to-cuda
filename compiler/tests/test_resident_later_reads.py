"""
A **Nest** stays on the host where a later statement may read a value that its
**Entry** would discard.
"""

import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    run_fortran_program,
)


class _Value(NamedTuple):
    """A variable of the routine's own that the **Nest** sets."""

    declaration: str

    # What the Nest sets and a later statement may read.
    reference: str

    # Why the Nest stays on the host where a later statement may read it.
    refusal: str


_SCALAR = _Value(
    "real(8) :: p",
    "p",
    "inline loop-written scalar is live after the entry nests",
)
_ARRAY = _Value(
    "real(8) :: p(2)",
    "p(1)",
    "inline private array is live after the entry nests",
)

_each_value = pytest.mark.parametrize(
    "value", [_SCALAR, _ARRAY], ids=["scalar", "array"]
)

_ROUTINE = """\
subroutine {name}(x, y, k, m)
  real(8), intent(inout) :: x(:)
  real(8), intent(out) :: y(:)
  integer, intent(in) :: k, m
  {declaration}
  integer :: i, n, trip
  p = 0
  n = 0
{statements}
{internal}
end subroutine
"""

# Its last iteration leaves 5 in ``p``.
_NEST = """\
do i = 1, size(x)
  {p} = abs(x(i))
  x(i) = {p} + 1
end do"""

_MAIN = dedent("""\
    program main
      use m
      implicit none
      real(8) :: x(5), y(1)
      x = [-4, 1, 2, -3, 5]
      call step(x, y, 1, 5)
      print '(i0)', nint(y(1))
    end program
    """)


def _write_routine(statements, value, *, name="step", internal=""):
    """
    Write a subroutine that sets ``p`` to 0 and runs ``statements``.

    There, ``NEST`` stands for the **Nest** and ``{p}`` for what it sets.
    """
    text = dedent(statements).replace("NEST", _NEST)
    return _ROUTINE.format(
        name=name,
        declaration=value.declaration,
        statements=text.format(p=value.reference),
        internal=internal,
    )


def _write_module(*routines):
    text = "\n".join(routines)
    return f"module m\nimplicit none\ncontains\n{text}end module\n"


def _prepare(directory, module):
    return prepare_sources(
        directory, {"m.f90": module}, ("m::step",), minimum_nests=0
    )


def _run_native(directory, module):
    """Run the original source with GNU Fortran and return ``y(1)``."""
    return run_fortran_program(directory / "native", [module], main=_MAIN)


# Each gives ``y(1)`` the value that the Nest leaves.
_READ = {
    "else sets": """\
        if (k == 1) then
        NEST
        else
          p = 3
        end if
        y(1) = {p}
        """,
    "else if sets": """\
        if (k == 1) then
        NEST
        else if (k == 2) then
          p = 3
        else
          p = 4
        end if
        y(1) = {p}
        """,
    "case default sets": """\
        select case (k)
        case (1)
        NEST
        case default
          p = 3
        end select
        y(1) = {p}
        """,
    "goto": """\
        10 continue
        y(1) = {p}
        if (n == 1) goto 20
        NEST
        n = n + 1
        goto 10
        20 continue
        """,
    "conditional goto": """\
        10 continue
        y(1) = {p}
        NEST
        n = n + 1
        if (n < 2) goto 10
        """,
    "computed goto": """\
        10 continue
        y(1) = {p}
        NEST
        n = n + 1
        goto (10, 20), n
        20 continue
        """,
    "arithmetic if": """\
        10 continue
        y(1) = {p}
        NEST
        n = n + 1
        if (n - 2) 10, 20, 20
        20 continue
        """,
    "goto skips assignment": """\
        NEST
        if (n == 0) goto 20
        p = 3
        20 continue
        y(1) = {p}
        """,
    "goto skips assignment above": """\
        10 continue
        if (n == 1) goto 20
        p = 3
        20 continue
        y(1) = {p}
        NEST
        n = n + 1
        if (n < 2) goto 10
        """,
    "exit from if around": """\
        blk: if (k > 0) then
        NEST
          if (k == 1) exit blk
          p = 1
        end if blk
        y(1) = {p}
        """,
    "exit from block around": """\
        blk: block
        NEST
          if (k == 1) exit blk
          p = 1
        end block blk
        y(1) = {p}
        """,
    "exit from associate around": """\
        blk: associate (z => k + 1)
        NEST
          if (z == 2) exit blk
          p = 1
        end associate blk
        y(1) = {p}
        """,
    "exit from select case around": """\
        blk: select case (k)
        case (1)
        NEST
          if (k == 1) exit blk
          p = 1
        case default
          p = 2
        end select blk
        y(1) = {p}
        """,
    "exit from if below": """\
        NEST
        blk: if (k == 1) then
          if (n == 0) exit blk
          p = 1
        else
          p = 2
        end if blk
        y(1) = {p}
        """,
    "exit from do below": """\
        NEST
        do
          if (n == 0) exit
          p = 3
          n = n - 1
        end do
        y(1) = {p}
        """,
    "exit from counted do below": """\
        NEST
        do trip = 1, 2
          if (n == 0) exit
          p = 3
        end do
        y(1) = {p}
        """,
    "cycle of counted do below": """\
        NEST
        do trip = 1, 2
          if (n == 0) cycle
          p = 3
        end do
        y(1) = {p}
        """,
    "end of file": """\
        open (77, status='scratch')
        NEST
        read (77, *, end=20) n
        p = 3
        20 continue
        y(1) = {p}
        """,
    "error": """\
        NEST
        open (77, file='missing/file', status='old', err=20)
        p = 3
        20 continue
        y(1) = {p}
        """,
}


@_each_value
@pytest.mark.parametrize("path", _READ)
def test_nest_stays_where_path_leads_to_read(tmp_path, path, value):
    module = _write_module(_write_routine(_READ[path], value))

    selection = _prepare(tmp_path, module).project["selection"]
    assert selection["entries"] == 0
    assert value.refusal in {item["reason"] for item in selection["rejected"]}

    assert _run_native(tmp_path, module) == "5\n"


# A loop around the Nest leads to the read, and the reason may be that of the
# loop.
_READ_IN_LOOP = {
    "next trip": """\
        do trip = 1, 2
          y(1) = {p}
        NEST
        end do
        """,
    "exit from do": """\
        do
        NEST
          if (n == 0) exit
          p = 3
        end do
        y(1) = {p}
        """,
    "exit from counted do": """\
        do trip = 1, 2
        NEST
          if (n == 0) exit
          p = 3
        end do
        y(1) = {p}
        """,
    "cycle of counted do": """\
        do trip = 1, 1
        NEST
          if (n == 0) cycle
          p = 3
        end do
        y(1) = {p}
        """,
}


@_each_value
@pytest.mark.parametrize("path", _READ_IN_LOOP)
def test_nest_stays_where_loop_around_it_leads_to_read(tmp_path, path, value):
    module = _write_module(_write_routine(_READ_IN_LOOP[path], value))

    assert _prepare(tmp_path, module).project["selection"]["entries"] == 0
    assert _run_native(tmp_path, module) == "5\n"


# No path leads to a read of the value that the Nest leaves.
_NOT_READ = {
    "goto skips other work": """\
        NEST
        if (n == 0) goto 20
        y(1) = 1
        20 continue
        """,
    "goto leads to assignment": """\
        10 p = 3
        y(1) = {p}
        NEST
        n = n + 1
        if (n < 2) goto 10
        """,
    "each trip sets": """\
        do trip = 1, 2
          p = 3
          y(1) = {p}
        NEST
        end do
        """,
    "else reads": """\
        if (k == 1) then
        NEST
        else
          y(1) = {p}
        end if
        """,
    "other case reads": """\
        select case (k)
        case (1)
        NEST
        case default
          y(1) = {p}
        end select
        """,
    "if around sets": """\
        blk: if (k > 0) then
        NEST
          p = 1
        end if blk
        y(1) = {p}
        """,
    "block around sets": """\
        blk: block
        NEST
          p = 1
        end block blk
        y(1) = {p}
        """,
    "associate around sets": """\
        blk: associate (z => k + 1)
        NEST
          p = z
        end associate blk
        y(1) = {p}
        """,
    "case around sets": """\
        blk: select case (k)
        case (1)
        NEST
          p = 1
        case default
          p = 2
        end select blk
        y(1) = {p}
        """,
    "each branch below sets": """\
        NEST
        blk: if (k == 1) then
          p = 1
        else
          p = 2
        end if blk
        y(1) = {p}
        """,
    "critical below": """\
        NEST
        critical
          y(1) = 1
        end critical
        """,
    "comment in block below": """\
        NEST
        block
          y(1) = 1
          ! Nothing reads the value.
          y(1) = 2
        end block
        """,
    "variable of block": """\
        NEST
        block
          real(8) :: p
          p = 3
          y(1) = p
        end block
        """,
}


@_each_value
@pytest.mark.parametrize("path", _NOT_READ)
def test_nest_becomes_entry_where_no_path_leads_to_read(tmp_path, path, value):
    module = _write_module(_write_routine(_NOT_READ[path], value))

    selection = _prepare(tmp_path, module).project["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


class _Alias(NamedTuple):
    """A way to read ``p`` that no later statement of the routine shows."""

    statements: str
    refusal: str
    declaration: str = _SCALAR.declaration
    internal: str = ""


_ALIASES = {
    "internal routine": _Alias(
        """\
        NEST
        call show()
        """,
        _SCALAR.refusal,
        internal=dedent("""\
            contains
            subroutine show()
              y(1) = p
            end subroutine
            """),
    ),
    "alternate return": _Alias(
        """\
        NEST
        call skip(*20)
        p = 3
        20 continue
        y(1) = p
        """,
        _SCALAR.refusal,
        internal=dedent("""\
            contains
            subroutine skip(*)
              return 1
            end subroutine
            """),
    ),
    "associate name": _Alias(
        """\
        associate (z => p)
        NEST
          y(1) = z
        end associate
        """,
        _SCALAR.refusal,
    ),
    "equivalence": _Alias(
        """\
        NEST
        y(1) = z
        """,
        "Equivalence_Stmt",
        declaration="real(8) :: p, z; equivalence (p, z)",
    ),
    "namelist": _Alias(
        """\
        NEST
        write (text, nml=values)
        p = 0
        read (text, nml=values)
        y(1) = p
        """,
        "Namelist_Stmt",
        declaration="real(8) :: p; character(80) :: text(3); namelist /values/ p",
    ),
    "pointer": _Alias(
        """\
        z => p
        NEST
        y(1) = z
        """,
        "inline private scalar association is uncertain: m::step::p",
        declaration="real(8), target :: p; real(8), pointer :: z",
    ),
    "save": _Alias(
        """\
        NEST
        y(1) = 5
        """,
        "inline scalar effects must remain in the original owner: m::step::p",
        declaration="real(8), save :: p",
    ),
}


@pytest.mark.parametrize("alias", _ALIASES)
def test_nest_stays_where_scalar_may_be_read_by_other_means(tmp_path, alias):
    statements, refusal, declaration, internal = _ALIASES[alias]
    value = _SCALAR._replace(declaration=declaration)
    module = _write_module(_write_routine(statements, value, internal=internal))

    selection = _prepare(tmp_path, module).project["selection"]
    assert selection["entries"] == 0
    (rejected,) = selection["rejected"]
    assert refusal in rejected["reason"]

    assert _run_native(tmp_path, module) == "5\n"


def _write_counter_read(upper):
    """
    Write a Nest up to ``upper`` whose DO variable the second visit to label 10
    reads.
    """
    return f"""\
        i = 0
        10 continue
        y(1) = i
        do i = 1, {upper}
          x(i) = x(i) + 1
        end do
        n = n + 1
        if (n < 2) goto 10
        """


def test_host_restores_loop_variable_that_goto_leads_back_to(tmp_path):
    module = _write_module(_write_routine(_write_counter_read("m"), _SCALAR))

    prepared, texts = _prepare(tmp_path, module)
    assert prepared["selection"]["entries"] == 1

    # After the Entry, the loop without its statements.
    assert re.search(r"do i = 1, m\n\s*end do\n", texts["m.f90"])

    assert _run_native(tmp_path, module) == "6\n"


def test_nest_stays_where_it_may_change_bound_of_variable_read_later(tmp_path):
    module = _write_module(
        _write_routine(_write_counter_read("size(x)"), _SCALAR)
    )

    selection = _prepare(tmp_path, module).project["selection"]
    assert selection["entries"] == 0
    assert [item["reason"] for item in selection["rejected"]] == [
        _SCALAR.refusal
    ]

    assert _run_native(tmp_path, module) == "6\n"


@_each_value
def test_nest_stays_where_included_file_may_read_value(tmp_path, value):
    module = _write_module(_write_routine("NEST\ninclude 'read.inc'\n", value))
    (tmp_path / "read.inc").write_text(f"y(1) = {value.reference}\n")

    assert _prepare(tmp_path, module).project["selection"]["entries"] == 0


class _DeviceCase(NamedTuple):
    """A routine, and what it leaves in ``y(1)`` and launches."""

    statements: str
    value: _Value
    result: int
    launches: int


_DEVICE = {
    "after_branch": _DeviceCase(_READ["else sets"], _SCALAR, 5, 0),
    "after_branch_array": _DeviceCase(_READ["else sets"], _ARRAY, 5, 0),
    "after_goto": _DeviceCase(_READ["conditional goto"], _SCALAR, 5, 0),
    "after_goto_array": _DeviceCase(_READ["conditional goto"], _ARRAY, 5, 0),
    "counter": _DeviceCase(_write_counter_read("m"), _SCALAR, 6, 2),
    "counter_bound": _DeviceCase(_write_counter_read("size(x)"), _SCALAR, 6, 0),
    "set_again": _DeviceCase(
        _NOT_READ["goto leads to assignment"], _SCALAR, 3, 2
    ),
    "set_again_array": _DeviceCase(
        _NOT_READ["goto leads to assignment"], _ARRAY, 3, 2
    ),
}

# This Entry leaves the newest ``x`` on the device before each of the others.
_SHIFT = dedent("""\
    subroutine shift(x)
      real(8), intent(inout) :: x(:)
      integer :: i
      do i = 1, size(x)
        x(i) = x(i) + 1
      end do
    end subroutine
    """)


@pytest.mark.cuda
def test_device_run_gives_original_values(tmp_path, resident_builder):
    module = _write_module(
        _SHIFT,
        *(
            _write_routine(case.statements, case.value, name=name)
            for name, case in _DEVICE.items()
        ),
    )
    calls = "\n".join(
        "x = [-5, 0, 1, -4, 4]; call shift(x); "
        f"call {name}(x, y, 1, 5); print '(6(i0, 1x))', nint(y), nint(x)"
        for name in _DEVICE
    )
    program = dedent(f"""\
        program main
          use m
          implicit none
          real(8) :: x(5), y(1)
          !$fort enter
        {calls}
          !$fort leave
        end program
        """)
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": module},
        {"main": program},
        ("m::*",),
        minimum_nests=0,
    )

    output = check_queue_modes(
        binaries,
        "main",
        tmp_path,
        launches=sum(1 + case.launches for case in _DEVICE.values()),
    )
    results = [int(line.split()[0]) for line in output.splitlines()]
    assert results == [case.result for case in _DEVICE.values()]
