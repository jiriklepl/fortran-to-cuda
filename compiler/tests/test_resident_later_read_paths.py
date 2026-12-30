"""
Later statements read what a **Nest** leaves in a scalar or a private array,
whichever path leads there and however the compiler changes the Nest.

Each path is one program that runs every kind of Nest with every way to assign
the variable before the read. All combinations therefore cost no more builds
than ``PairwiseCases`` would.
"""

from collections.abc import Mapping
from itertools import product
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_host_entries_support import (
    run_routines,
    write_module,
    write_nest,
    write_routine,
)

pytestmark = pytest.mark.native


class Nest(NamedTuple):
    """A **Nest** of ``write_nest`` that sets ``{p}`` to 5."""

    kind: str
    declaration: str = "integer :: p"

    # What stands for ``{p}``.
    reference: str = "p"


NESTS = {
    "plain": Nest("PLAIN"),
    "private array": Nest("PLAIN", "integer :: p(2)", "p(1)"),
    "reduction": Nest("MAXIMUM"),
    "scattered sum": Nest("HISTOGRAM"),
    "reduction and update": Nest("MAXIMUM_AND_UPDATE"),
}

# How many Entries a visit of each Nest runs if nothing reads ``{p}`` later.
# The compiler splits none in a BLOCK, an ASSOCIATE or a loop with a CYCLE.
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
    # The EXIT keeps the construct in the prepared source.
    "exit from associate": PathToRead(
        """\
        part: associate (next => n)
          NEST
          if (k == 1) exit part
          ASSIGN_ON_SOME_PATHS
        end associate part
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
    "below select case": PathToRead("""\
        select case (k)
        case (1)
          NEST
        case default
          ASSIGN_ON_SOME_PATHS
        end select
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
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


def _write_routine(name: str, path: str, assigned: str, nest: Nest) -> str:
    """Write a routine that follows the path around ``nest``."""
    statements = PATHS[path].statements
    for place in ("ASSIGN_ON_SOME_PATHS", "ASSIGN_ON_EVERY_PATH"):
        assigns = place == ASSIGNMENTS[assigned]
        statements = statements.replace(place, "p = 3" if assigns else "")
    return write_routine(
        name,
        "p = 0\n"
        + dedent(statements)
        .format(p=nest.reference)
        .replace("NEST\n", write_nest(nest.kind, nest.reference)),
        nest.declaration,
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
        tmp_path, write_module(routines), [*cases], host_runtime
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
