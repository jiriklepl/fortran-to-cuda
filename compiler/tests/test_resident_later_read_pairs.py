"""
Later statements read what a **Nest** leaves in a scalar or a private array,
whichever path leads there and however the compiler changes the Nest.
"""

from collections.abc import Mapping
from itertools import product
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_host_entries_support import run_routines

pytestmark = pytest.mark.native


class Nest(NamedTuple):
    """A **Nest** whose last iteration sets ``{p}`` to 5."""

    statements: str
    declaration: str = "integer :: p"

    # What stands for ``{p}``.
    reference: str = "p"


_PLAIN = """\
    do i = 1, size(x)
      {p} = abs(x(i))
      x(i) = {p} + 1
    end do
    """
NESTS = {
    "plain": Nest(_PLAIN),
    "private array": Nest(_PLAIN, "integer :: p(2)", "p(1)"),
    "reduction": Nest("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
        end do
        """),
    "scattered sum": Nest("""\
        !$fort reduction(+: hist) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          hist({p}) = hist({p}) + 1
        end do
        """),
    # Both halves of the split Nest compute the value.
    "reduction and update": Nest("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
          x(i) = x(i) + 1
        end do
        """),
}

# How many Entries a visit of each Nest runs if nothing reads ``{p}`` later.
# The compiler splits none in a BLOCK, a SELECT CASE or a loop with a CYCLE.
WHOLE = dict.fromkeys(NESTS, 1) | {"reduction and update": 0}
SPLIT = WHOLE | {"reduction and update": 2}

# Where a path has ``p = 3``, for each way to assign ``p`` before the read:
# - the run of the program takes the only path around the first;
# - no path leads around the second.
ASSIGNMENTS = {
    "none": "",
    "some paths": "ASSIGN_ON_SOME_PATHS",
    "every path": "ASSIGN_ON_EVERY_PATH",
}


class PathToRead(NamedTuple):
    """
    Statements that lead from ``NEST`` to a read of ``{p}``.

    At first, ``k`` is 1, and ``n`` and ``{p}`` are 0. ``y(1)`` becomes 5 if the
    read finds the value of the Nest.
    """

    statements: str
    launches: Mapping[str, int] = SPLIT

    # How often the Nest runs if the read finds another value.
    visits: int = 1

    leads_to_read: bool = True


PATHS = {
    "fall through": PathToRead("""\
        NEST
        if (k == 2) then
          ASSIGN_ON_SOME_PATHS
        end if
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "counted do": PathToRead(
        """\
        do trip = 1, 2
          if (trip == 1) then
            ASSIGN_ON_SOME_PATHS
          end if
          ASSIGN_ON_EVERY_PATH
          y(1) = {p}
          NEST
        end do
        """,
        visits=2,
    ),
    # A second trip runs unless the condition reads 5.
    "do while condition": PathToRead(
        """\
        do while (n < 2 .and. {p} /= 5)
          NEST
          if (k == 2) then
            ASSIGN_ON_SOME_PATHS
          end if
          ASSIGN_ON_EVERY_PATH
          n = n + 1
        end do
        y(1) = 6 - n
        """,
        visits=2,
    ),
    "cycle of do around": PathToRead(
        """\
        do trip = 1, k
          NEST
          if (k == 1) cycle
          ASSIGN_ON_SOME_PATHS
        end do
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """,
        launches=WHOLE,
    ),
    "exit from do around": PathToRead("""\
        do
          NEST
          if (k == 1) exit
          ASSIGN_ON_SOME_PATHS
        end do
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "exit from if around": PathToRead("""\
        part: if (k < 3) then
          NEST
          if (k == 1) exit part
          ASSIGN_ON_SOME_PATHS
        end if part
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "exit from if below": PathToRead("""\
        NEST
        part: if (k < 3) then
          if (k == 1) exit part
          ASSIGN_ON_SOME_PATHS
        else
          ASSIGN_ON_SOME_PATHS
        end if part
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "exit from block": PathToRead(
        """\
        part: block
          NEST
          if (k == 1) exit part
          ASSIGN_ON_SOME_PATHS
        end block part
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """,
        launches=WHOLE,
    ),
    "below if": PathToRead("""\
        if (k == 1) then
          NEST
        else
          ASSIGN_ON_SOME_PATHS
        end if
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "below select case": PathToRead(
        """\
        select case (k)
        case (1)
          NEST
        case default
          ASSIGN_ON_SOME_PATHS
        end select
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """,
        # The directives keep the construct, in which the compiler rewrites no
        # reduction and joins no Nests of a scattered sum.
        launches=WHOLE | {"reduction": 0, "scattered sum": 3},
    ),
    "other branch": PathToRead(
        """\
        if (k == 1) then
          NEST
        else
          y(1) = {p}
        end if
        """,
        leads_to_read=False,
    ),
    "other branch in next trip": PathToRead("""\
        do trip = 1, 2
          if (trip == 1) then
            NEST
          else
            if (k == 2) then
              ASSIGN_ON_SOME_PATHS
            end if
            ASSIGN_ON_EVERY_PATH
            y(1) = {p}
          end if
        end do
        """),
}

MODULE = dedent("""\
    module m
    implicit none
    contains
    {}
    end module
    """)
ROUTINE = dedent("""\
    subroutine {name}(x, y, s, hist, k)
      integer, intent(inout) :: x(:), y(:), s, hist(:)
      integer, intent(in) :: k
      {declaration}
      integer :: i, n, trip
      p = 0
      n = 0
    {statements}
    end subroutine
    """)


def _write_routine(name: str, path: str, assigned: str, nest: Nest) -> str:
    """Write a routine that follows the path around ``nest``."""
    statements = PATHS[path].statements
    for place in ("ASSIGN_ON_SOME_PATHS", "ASSIGN_ON_EVERY_PATH"):
        assigns = place == ASSIGNMENTS[assigned]
        statements = statements.replace(place, "p = 3" if assigns else "")
    return ROUTINE.format(
        name=name,
        declaration=nest.declaration,
        statements=dedent(statements)
        .replace("NEST\n", dedent(nest.statements))
        .format(p=nest.reference),
    )


@pytest.mark.parametrize("path", PATHS)
def test_later_read_finds_value_of_nest(tmp_path, host_runtime, path):
    statements, launches, visits, leads_to_read = PATHS[path]
    cases = {
        f"step{number}": case
        for number, case in enumerate(product(ASSIGNMENTS, NESTS))
        if ASSIGNMENTS[case[0]] in statements
    }
    routines = "".join(
        _write_routine(name, path, assigned, NESTS[nest])
        for name, (assigned, nest) in cases.items()
    )
    original, prepared, _ = run_routines(
        tmp_path, MODULE.format(routines), [*cases], host_runtime
    )

    # The original program shows whether the read finds the value of the Nest.
    unread = {
        name
        for name, (assigned, _) in cases.items()
        if assigned == "every path" or not leads_to_read
    }
    assert {
        name for name, run in original.items() if run.values[0] != 5
    } == unread
    assert {name: run.values for name, run in prepared.items()} == {
        name: run.values for name, run in original.items()
    }

    # Without a read, every Nest runs in Entries.
    assert {name: prepared[name].launches for name in unread} == {
        name: visits * launches[cases[name][1]] for name in unread
    }
