"""
Later statements read what a **Nest** leaves in a scalar or a private array,
whichever path leads there and however the compiler changes the Nest.
"""

from collections.abc import Iterator, Mapping
from itertools import product
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    prepare_sources,
    run_fortran_program,
)
from compiler.tests.resident_host_entries_support import (
    build_host_runtime,
    write_host_sources,
)

pytestmark = pytest.mark.native


# The last iteration of each Nest sets ``{p}`` to 5.
# A second visit may find other values in ``x``.
NESTS = {
    "plain": """\
        do i = 1, size(x)
          {p} = abs(x(i))
          x(i) = {p} + 1
        end do
        """,
    "reduction": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
        end do
        """,
    "scattered sum": """\
        !$fort reduction(+: hist) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          hist({p}) = hist({p}) + 1
        end do
        """,
    # Both halves of the split Nest compute the value.
    "reduction and update": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          {p} = abs(x(i))
          s = max(s, {p})
          x(i) = x(i) + 1
        end do
        """,
    # Only the half with the update does.
    "reduction beside update": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          s = max(s, abs(x(i)))
          {p} = abs(x(i))
          x(i) = {p} + 1
        end do
        """,
}

# How many Entries a visit of each Nest runs if nothing reads ``{p}`` later.
# The compiler splits none in a BLOCK, an ASSOCIATE, a SELECT CASE or a loop
# with a CYCLE.
WHOLE = {"plain": 1, "reduction": 1, "scattered sum": 1}
SPLIT = {"reduction and update": 2, "reduction beside update": 2}

# A reduction or scattered sum that needs a private array stays on the host.
NESTS_WITH_ARRAY = ("plain", "reduction beside update")

# How the routine declares each kind of value, and what stands for ``{p}``.
DECLARATIONS = {"scalar": "integer :: p", "private array": "integer :: p(2)"}
REFERENCES = {"scalar": "p", "private array": "p(1)"}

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

    At first, ``k`` is 1, ``n`` and ``{p}`` are 0 and ``line`` is '7'.
    ``y(1)`` becomes 5 if the read finds the value of the Nest.
    """

    statements: str

    # How many Entries a visit of each Nest runs there if nothing reads ``{p}``.
    # The compiler leaves any other Nest on the host.
    launches: Mapping[str, int] = WHOLE | SPLIT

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
    "do while": PathToRead(
        """\
        do while (n < 2)
          if (n == 0) then
            ASSIGN_ON_SOME_PATHS
          end if
          ASSIGN_ON_EVERY_PATH
          y(1) = {p}
          NEST
          n = n + 1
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
    "plain do": PathToRead("""\
        do
          if (n == 0) then
            ASSIGN_ON_SOME_PATHS
          end if
          ASSIGN_ON_EVERY_PATH
          y(1) = {p}
          if (n == 1) exit
          NEST
          n = n + 1
        end do
        """),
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
    "exit from do below": PathToRead("""\
        NEST
        do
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
    "exit from associate": PathToRead(
        """\
        part: associate (next => k + 1)
          NEST
          if (next == 2) exit part
          ASSIGN_ON_SOME_PATHS
        end associate part
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """,
        launches=WHOLE,
    ),
    # In a SELECT CASE with a name, the compiler finds no reduction and does not
    # join the Nests of a scattered sum.
    "exit from select case": PathToRead(
        """\
        part: select case (k)
        case (1)
          NEST
          if (k == 1) exit part
          ASSIGN_ON_SOME_PATHS
        end select part
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """,
        launches={"plain": 1, "scattered sum": 3},
    ),
    "goto forward": PathToRead("""\
        NEST
        if (k == 1) goto 20
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "goto backward": PathToRead(
        """\
        10 continue
        if (n == 1) goto 20
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        NEST
        n = n + 1
        if (n < 2) goto 10
        """,
        visits=2,
    ),
    "computed goto": PathToRead(
        """\
        10 continue
        if (n == 0) then
          ASSIGN_ON_SOME_PATHS
        end if
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        NEST
        n = n + 1
        goto (10, 20), n
        20 continue
        """,
        visits=2,
    ),
    "arithmetic if": PathToRead("""\
        NEST
        if (k - 1) 10, 20, 10
        10 continue
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "end of file": PathToRead("""\
        NEST
        read (line, *, end=20) n, n
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "error in read": PathToRead("""\
        NEST
        read (line, '(l1)', err=20) found
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
    "alternate return": PathToRead("""\
        NEST
        call leave(*20)
        ASSIGN_ON_SOME_PATHS
        20 continue
        ASSIGN_ON_EVERY_PATH
        y(1) = {p}
        """),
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
        launches=WHOLE,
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
    "other case": PathToRead(
        """\
        select case (k)
        case (1)
          NEST
        case default
          y(1) = {p}
        end select
        """,
        launches=WHOLE,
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
    "other case after goto": PathToRead(
        """\
        10 continue
        select case (n)
        case (0)
          NEST
          n = n + 1
          goto 10
        case default
          if (k == 2) then
            ASSIGN_ON_SOME_PATHS
          end if
          ASSIGN_ON_EVERY_PATH
          y(1) = {p}
        end select
        """,
        launches=WHOLE,
    ),
}


class Case(NamedTuple):
    """The keys of ``PATHS``, ``ASSIGNMENTS``, ``NESTS`` and ``REFERENCES``."""

    path: str
    assigned: str
    nest: str
    value: str

    def is_valid(self) -> bool:
        """
        Tell whether the path has such an assignment, and the compiler would
        change the Nest if nothing read the value.
        """
        path = PATHS[self.path]
        return (
            ASSIGNMENTS[self.assigned] in path.statements
            and self.nest in path.launches
            and (self.value == "scalar" or self.nest in NESTS_WITH_ARRAY)
        )

    def is_read(self) -> bool:
        """Tell whether some path brings the value of the Nest to the read."""
        return PATHS[self.path].leads_to_read and self.assigned != "every path"

    def write(self, name: str) -> str:
        """Write a routine that follows the path."""
        statements = PATHS[self.path].statements
        for place in ("ASSIGN_ON_SOME_PATHS", "ASSIGN_ON_EVERY_PATH"):
            assigns = place == ASSIGNMENTS[self.assigned]
            statements = statements.replace(place, "p = 3" if assigns else "")

        return ROUTINE.format(
            name=name,
            declaration=DECLARATIONS[self.value],
            statements=dedent(statements)
            .replace("NEST\n", dedent(NESTS[self.nest]))
            .format(p=REFERENCES[self.value]),
        )


ROUTINE = dedent("""\
    subroutine {name}(x, y, s, hist, k, line)
      integer, intent(inout) :: x(:), y(:), s, hist(:)
      integer, intent(in) :: k
      character(*), intent(in) :: line
      {declaration}
      integer :: i, n, trip
      logical :: found
      p = 0
      n = 0
    {statements}
    end subroutine
    """)

MODULE = dedent("""\
    module m
      implicit none
      interface
        subroutine leave(*)
        end subroutine
      end interface
    contains
    {routines}
    end module
    """)

# ``leave`` is not in the module, where the compiler drops the value of RETURN
# (#501).
MAIN = dedent("""\
    program main
      use, intrinsic :: iso_c_binding, only: c_int, c_size_t
      use fort_resident_application, only: resident
      use host_entries, only: launches
      use m
      implicit none
      integer :: x(5), y(1), s, hist(5)
    {calls}
      call resident%close()
    end program
    subroutine leave(*)
      return 1
    end subroutine
    """)
CALL = dedent("""\
    x = [-4, 1, 2, -3, 5]
    y = 0
    s = 0
    hist = 0
    launches = 0
    call resident%begin_epoch(0_c_int, 1048576_c_size_t)
    call {name}(x, y, s, hist, 1, '7')
    call resident%end_epoch()
    print '(*(i0, 1x))', launches, y, x, s, hist
    """)

# The examples of the issues that found the reads.
REGRESSIONS = (
    Case("goto backward", "none", "plain", "scalar"),
    Case("goto backward", "none", "plain", "private array"),
    Case("below if", "some paths", "plain", "scalar"),
    Case("counted do", "none", "reduction", "scalar"),
    Case("counted do", "none", "scattered sum", "scalar"),
    Case("below if", "some paths", "reduction and update", "scalar"),
)


def _list_varied_cases() -> Iterator[Case]:
    """
    List each **Nest** on each path, with one of the assignments in turn and a
    private array where it can be one.
    """
    for path_number, path in enumerate(PATHS):
        for nest_number, nest in enumerate(NESTS):
            value = "private array" if nest in NESTS_WITH_ARRAY else "scalar"
            cases = [Case(path, place, nest, value) for place in ASSIGNMENTS]
            valid = [case for case in cases if case.is_valid()]
            if valid:
                yield valid[(path_number + nest_number) % len(valid)]


CASES = PairwiseCases(
    valid=(
        case
        for names in product(PATHS, ASSIGNMENTS, NESTS, REFERENCES)
        if (case := Case(*names)).is_valid()
    ),
    defaults=dict.fromkeys(
        (
            *REGRESSIONS,
            Case("goto forward", "none", "reduction beside update", "scalar"),
            Case("exit from select case", "some paths", "plain", "scalar"),
            *_list_varied_cases(),
        )
    ),
    exhaustive_env="FORT_TEST_LATER_READS_EXHAUSTIVE",
)


def test_later_reads_cover_pairs():
    CASES.assert_coverage(required=REGRESSIONS)


class Run(NamedTuple):
    """What a call of a routine leaves."""

    # How many Entries ran.
    launches: int

    # First ``y(1)``.
    values: list[int]


@pytest.fixture(scope="module", name="host_runtime")
def provide_host_runtime(build_cache, reference_runtime):
    return build_host_runtime(build_cache, reference_runtime)


@pytest.mark.parametrize("path", PATHS)
def test_later_read_finds_value_of_nest(tmp_path, host_runtime, path):
    cases = [case for case in CASES.select() if case.path == path]
    names = [f"step{number}" for number, _ in enumerate(cases)]
    routines = "".join(map(Case.write, cases, names))
    module = MODULE.format(routines=routines)
    main = MAIN.format(calls="".join(CALL.format(name=name) for name in names))

    def run_routines(directory: str, source: str) -> dict[Case, Run]:
        printed = run_fortran_program(
            tmp_path / directory, [source, main], host_runtime
        )
        rows = [map(int, line.split()) for line in printed.splitlines()]
        return {
            case: Run(launches, values)
            for case, (launches, *values) in zip(cases, rows, strict=True)
        }

    # The original program shows whether the read finds the value of the Nest.
    original = run_routines("original", module)
    assert {case: run.values[0] == 5 for case, run in original.items()} == {
        case: case.is_read() for case in cases
    }

    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": module}, ("m::*",), minimum_nests=0
    )
    result = run_routines("prepared-run", write_host_sources(prepared))
    assert {case: run.values for case, run in result.items()} == {
        case: run.values for case, run in original.items()
    }

    # Without a read, every Nest runs in Entries.
    assert {
        case: run.launches for case, run in result.items() if not case.is_read()
    } == {
        case: PATHS[path].visits * PATHS[path].launches[case.nest]
        for case in cases
        if not case.is_read()
    }
