"""
A **Nest** stays on the host where the **Routine** may read a value that an
**Entry** or a rewritten Nest would discard.
"""

import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.resident_host_entries_support import run_routines
from compiler.tests.source_paths import RESIDENT

# The last iteration of each leaves 5 in ``p``, and in ``i`` the value 6.
NESTS = {
    "PLAIN": """\
        do i = 1, size(x)
          p = abs(x(i))
          x(i) = p + 1
        end do
        """,
    "PRIVATE_ARRAY": """\
        do i = 1, 5
          w(2) = abs(x(i))
          x(i) = w(2) + 1
        end do
        """,
    "MAXIMUM": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          s = max(s, p)
        end do
        """,
    "HISTOGRAM": """\
        !$fort reduction(+: hist) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          hist(p) = hist(p) + 1
        end do
        """,
    "MAXIMUM_AND_UPDATE": """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          s = max(s, p)
          x(i) = x(i) + 1
        end do
        """,
}


class Example(NamedTuple):
    """
    A routine of ``statements``, where the keys of ``NESTS`` stand for a
    **Nest**.

    At first, ``k`` is 1, and ``n``, ``p`` and ``w`` are 0.
    """

    statements: str

    # What the routine leaves in ``y(1)``, and how many Entries it runs.
    y: int = 5
    launches: int = 0

    declarations: str = ""
    internal: str = ""

    def write(self, name: str) -> str:
        """Write the routine."""
        statements = dedent(self.statements)
        for nest, text in NESTS.items():
            pattern = rf"\b{nest}\n"
            statements = re.sub(pattern, dedent(text), statements)
        return _ROUTINE.format(
            name=name,
            declarations=dedent(self.declarations) or "integer :: p",
            statements=statements,
            internal=self.internal,
        )


_ASSIGNMENTS = RESIDENT / "later_reads/assignments.f90"
_MODULE = dedent("""\
    module m
    implicit none
    contains
    subroutine set_all(values)
      integer, intent(out) :: values(:)
      values = 3
    end subroutine
    subroutine set_value(value)
      integer, intent(out) :: value
      value = 3
    end subroutine
    subroutine set_some(n, values)
      integer, intent(in) :: n
      integer, intent(out) :: values(n)
      values = 3
    end subroutine
    {}
    end module
    """)
_ROUTINE = dedent("""\
    subroutine {name}(x, y, s, hist, k)
      {declarations}
      integer, intent(inout) :: x(:), y(:), s, hist(:)
      integer, intent(in) :: k
      integer :: i, n, trip, w(2)
      n = 0
      w = 0
    {statements}
    {internal}
    end subroutine
    """)

_SHOW = dedent("""\
    contains
    subroutine show()
      y(1) = p
    end subroutine
    """)

# The values that a jump, a loop or another name still reads.
READ = {
    "array_after_goto": Example("""\
        10 continue
        y(1) = w(2)
        PRIVATE_ARRAY
        n = n + 1
        if (n < 2) goto 10
        """),
    "after_goto": Example("""\
        p = 0
        10 continue
        y(1) = p
        PLAIN
        n = n + 1
        if (n < 2) goto 10
        """),
    "maximum_after_goto": Example("""\
        p = 0
        10 continue
        y(1) = p
        MAXIMUM
        n = n + 1
        if (n < 2) goto 10
        """),
    "histogram_in_loop": Example("""\
        p = 0
        do trip = 1, 2
          y(1) = p
          HISTOGRAM
        end do
        """),
    "case_of_first_trip": Example("""\
        do trip = 1, 2
          select case (trip)
          case (1)
            p = 3
          end select
          y(1) = p
          MAXIMUM
        end do
        """),
    # The bound of this Nest keeps the host from restoring its variable.
    "variable_of_loop": Example(
        """\
        i = 0
        do trip = 1, 2
          y(1) = i
          PLAIN
        end do
        """,
        y=6,
    ),
    "internal_routine": Example(
        """\
        p = 0
        MAXIMUM
        call show()
        """,
        internal=_SHOW,
    ),
    "routine_pointer": Example(
        """\
        p = 0
        run => show
        MAXIMUM
        call run()
        """,
        declarations="""\
        integer :: p
        procedure(), pointer :: run
        """,
        internal=_SHOW,
    ),
    "saved": Example(
        """\
        y(1) = p
        MAXIMUM
        """,
        y=0,
        declarations="integer, save :: p = 0",
    ),
    "calls_saved": Example("call saved(x, y, s, hist, k)\n"),
    "set_by_data": Example(
        """\
        y(1) = p
        HISTOGRAM
        """,
        y=0,
        declarations="""\
        integer :: p
        data p /0/
        """,
    ),
    "calls_set_by_data": Example("call set_by_data(x, y, s, hist, k)\n"),
    "namelist": Example(
        """\
        p = 0
        MAXIMUM
        write (text, nml=group)
        if (any(index(text, '5') > 0)) y(1) = 5
        """,
        declarations="""\
        integer :: p
        character(40) :: text(3)
        namelist /group/ p
        """,
    ),
    "equivalence": Example(
        """\
        p = 0
        MAXIMUM
        y(1) = r
        """,
        declarations="""\
        integer :: p, r
        equivalence (p, r)
        """,
    ),
    "pointer": Example(
        """\
        p = 0
        r => p
        MAXIMUM
        y(1) = r
        """,
        declarations="""\
        integer, target :: p
        integer, pointer :: r
        """,
    ),
    "associate_name": Example("""\
        p = 0
        associate (r => p)
          MAXIMUM
          y(1) = r
        end associate
        """),
    "name_in_nest": Example("""\
        n = 0
        associate (p => n)
          MAXIMUM
        end associate
        y(1) = n
        """),
    "other_variable_of_block": Example("""\
        p = 0
        MAXIMUM
        block
          integer :: p
          p = 3
        end block
        y(1) = p
        """),
    "part_of_array": Example("""\
        do trip = 1, 2
          y(1) = w(2)
          PRIVATE_ARRAY
          call set_some(1, w)
        end do
        """),
    "routine_that_block_names": Example("""\
        PLAIN
        block
          use numbers
          call set_value(p)
        end block
        y(1) = p
        """),
    # These assignments add to what ``p`` holds.
    "defined_assignment": Example(
        """\
        p = 0
        do trip = 1, 2
          y(1) = p
          PLAIN
          p = none
        end do
        """,
        declarations="""\
        use counts
        integer :: p
        type(count) :: none
        """,
    ),
    "defined_assignment_below_maximum": Example(
        """\
        MAXIMUM
        p = none
        y(1) = p
        """,
        declarations="""\
        use counts
        integer :: p
        type(count) :: none
        """,
    ),
    "result_of_either_module": Example(
        """\
        PLAIN
        block
          use numbers
          p = pick(k == 1)
        end block
        y(1) = p
        """,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
}

# Nothing reads the values that these Nests leave.
UNREAD = {
    "whole_array": Example(
        """\
        do trip = 1, 2
          y(1) = w(2)
          PRIVATE_ARRAY
          call set_all(w)
        end do
        """,
        y=3,
        launches=2,
    ),
    "histogram_below_goto": Example(
        """\
        if (k == 1) goto 10
        y(1) = 1
        10 p = 3
        HISTOGRAM
        p = 3
        y(1) = p
        """,
        y=3,
        launches=1,
    ),
    "routine_that_sets_scalar": Example(
        """\
        PLAIN
        call set_value(p)
        y(1) = p
        """,
        y=3,
        launches=1,
    ),
    "literal_beside_defined_assignment": Example(
        """\
        PLAIN
        p = 3
        y(1) = p
        """,
        y=3,
        launches=1,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
    "result_beside_other_assignments": Example(
        """\
        PLAIN
        p = give_three()
        y(1) = p
        MAXIMUM
        p = give_three()
        y(1) = p
        """,
        y=3,
        launches=2,
        declarations="""\
        use points
        integer :: p
        """,
    ),
    # The assignment reads what the Nest left on the device.
    "array_read_by_defined_assignment": Example(
        """\
        do i = 1, 5
          base(i) = base(i) + x(i)
        end do
        p = 3
        block
          use numbers
          p = pick(k == 1)
        end block
        y(1) = p
        """,
        y=4,
        launches=1,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
    # The loop runs on the host, with sums that the first Nest left on the
    # device.
    "histogram_in_case": Example(
        """\
        HISTOGRAM
        do trip = 1, 2
          select case (k + 1)
          case (2)
            HISTOGRAM
          end select
        end do
        y(1) = hist(5)
        """,
        y=3,
        launches=1,
    ),
    "array_beside_maximum": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        do trip = 1, 2
          associate (next => k + 1)
            MAXIMUM
            x(1) = x(1) + next
          end associate
        end do
        y(1) = x(1)
        """,
        y=1,
        launches=1,
    ),
    # **Host access** ahead of the inner loop has to name ``x``.
    "associate_name_in_access": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        associate (q => hist, before => s + 1)
          s = s + before
          do trip = 1, 2
            q(1) = q(1) + 1
            associate (q => x, next => s + 1)
              s = s + next
              q(2) = q(2) + next
            end associate
          end do
        end associate
        y(1) = x(2)
        """,
        y=8,
        launches=1,
    ),
    # The loop keeps its directive, in the branch of an IF.
    "observed_in_case": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        trip = 0
        do while (trip < 2)
          trip = trip + 1
          select case (k)
          case (1) ! One.
            !$fort observe(x)
            do i = 1, 5
              !$fort host
              hist(i) = hist(i) + x(i)
            end do
          end select
        end do
        y(1) = hist(5)
        """,
        y=12,
        launches=1,
    ),
    # This directive goes above the IF.
    "observed_above_case": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        trip = 0
        do while (trip < 2)
          trip = trip + 1
          select case (k)
          !$fort observe(x)
          case (1)
            do i = 1, 5
              !$fort host
              hist(i) = hist(i) + x(i)
            end do
          end select
        end do
        y(1) = hist(5)
        """,
        y=12,
        launches=1,
    ),
    # The host restores the variable, which only the bounds decide.
    "variable_of_loop": Example(
        """\
        i = 0
        do trip = 1, 2
          y(1) = i
          do i = 1, 5
            x(i) = x(i) + 1
          end do
        end do
        """,
        y=6,
        launches=2,
    ),
}


# A split of these would leave both halves on the host.
WHOLE = {
    "read_below": Example("""\
        MAXIMUM_AND_UPDATE
        y(1) = p
        """),
    "read_in_loop": Example("""\
        do trip = 1, 2
          x(5) = 5
          MAXIMUM_AND_UPDATE
          y(1) = p
        end do
        """),
    "read_by_condition": Example("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          if (p > 1) s = max(s, x(i))
          x(i) = x(i) + 1
        end do
        y(1) = p
        """),
    "read_through_other": Example("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          n = p + 1
          s = max(s, n)
          x(i) = x(i) + 1
        end do
        y(1) = p
        """),
    "other_branch_sets": Example("""\
        if (k == 1) then
          MAXIMUM_AND_UPDATE
        else
          p = 3
        end if
        y(1) = p
        """),
}

# One half of these leaves the host, or may.
SPLIT = {
    "reduction_can_leave": Example(
        """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          s = max(s, x(i))
          x(i) = x(i) + 1
        end do
        y(1) = p
        """,
        launches=1,
    ),
    "set_before_read": Example(
        """\
        do trip = 1, 2
          MAXIMUM_AND_UPDATE
          p = 1
          y(1) = p
        end do
        """,
        y=1,
        launches=4,
    ),
    "unknown_read": Example("""\
        MAXIMUM_AND_UPDATE
        goto 10
        10 y(1) = p
        """),
}


def _write_module(examples):
    routines = "".join(
        example.write(name) for name, example in examples.items()
    )
    return _ASSIGNMENTS.read_text() + _MODULE.format(routines)


@pytest.mark.native
@pytest.mark.parametrize(
    ("examples", "splits"),
    [(READ, False), (UNREAD, False), (WHOLE, False), (SPLIT, True)],
    ids=["read", "unread", "whole", "split"],
)
def test_program_with_entries_gives_original_values(
    tmp_path, host_runtime, examples, splits
):
    original, prepared, project = run_routines(
        tmp_path, _write_module(examples), [*examples], host_runtime
    )
    assert {name: run.values for name, run in prepared.items()} == {
        name: run.values for name, run in original.items()
    }
    assert {
        name: (run.values[0], run.launches) for name, run in prepared.items()
    } == {name: (each.y, each.launches) for name, each in examples.items()}
    assert {
        record["routine"]
        for record in project["reductions"]
        if "split" in record
    } == ({f"m::{name}" for name in examples} if splits else set())


@pytest.mark.parametrize(
    ("name", "place", "reason"),
    [
        (
            "after_goto",
            "selection",
            "inline loop-written scalar is live after the entry nests",
        ),
        (
            "array_after_goto",
            "selection",
            "inline private array is live after the entry nests",
        ),
        (
            "maximum_after_goto",
            "reductions",
            "p may be read after the nest and no private clause names it",
        ),
    ],
)
def test_report_says_why_nest_stays(tmp_path, name, place, reason):
    module = _write_module({name: READ[name]})
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": module}, ("m::*",), minimum_nests=0
    )
    records = (
        prepared["selection"]["rejected"]
        if place == "selection"
        else prepared["reductions"]
    )
    assert reason in [record.get("reason") for record in records]


@pytest.mark.cuda
def test_device_run_gives_original_values(tmp_path, resident_builder):
    examples = {
        "after_goto": READ["after_goto"],
        "array_after_goto": READ["array_after_goto"],
        "histogram_in_loop": READ["histogram_in_loop"],
        "variable_of_loop": UNREAD["variable_of_loop"],
    }
    calls = "\n".join(
        "x = [-4, 1, 2, -3, 5]; hist = 0; "
        f"call {name}(x, y, s, hist, 1); print '(11(i0, 1x))', y, x, hist"
        for name in examples
    )
    program = dedent(f"""\
        program main
          use m
          implicit none
          integer :: x(5), y(1), s, hist(5)
          s = 0
          !$fort enter
        {calls}
          !$fort leave
        end program
        """)
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": _write_module(examples)},
        {"main": program},
        ("m::*",),
        minimum_nests=0,
    )
    output = check_queue_modes(
        binaries,
        "main",
        tmp_path,
        launches=sum(each.launches for each in examples.values()),
    )
    assert [int(line.split()[0]) for line in output.splitlines()] == [
        each.y for each in examples.values()
    ]
