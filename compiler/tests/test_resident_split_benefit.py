"""
A **Nest** that both reduces and updates is split in two unless both halves
would stay on the host.
"""

import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    prepare_sources,
    run_fortran_program,
)

_NEST = dedent("""\
    !$fort reduction(max: s) private(i)
    do i = 1, size(x)
      p = abs(x(i))
      s = max(s, p)
      x(i) = x(i) + 1
    end do
    """)

_MODULE = dedent("""\
    module sweep
    implicit none
    contains
    subroutine step(x, y, z, s, k)
      real(8), intent(inout) :: x(:), y(:), z
      {result}, intent(inout) :: s
      integer, intent(in) :: k
      {declaration}
      real(8) :: q
      integer :: i, n, trip
    {statements}
    {internal}
    end subroutine
    subroutine show(value)
      real(8), intent(in) :: value
      print '(i0)', nint(value)
    end subroutine
    end module
    """)

_MAIN = dedent("""\
    program main
      use sweep
      implicit none
      real(8) :: x(5), y(5), z
      {result} :: s
      x = [-4, 1, 2, -3, 5]
      y = 0
      z = 0
      s = 0
      call step(x, y, z, s, 1)
      print '(5(i0, 1x))', nint(x), nint(y), nint(z), int(s)
    end program
    """)


class Case(NamedTuple):
    """A **Routine** around a **Nest**, and what a program prints after it."""

    # ``NEST`` stands for the Nest.
    statements: str

    # The elements of ``x`` and of ``y``, then ``z`` and ``s``.
    printed: str

    nest: str = _NEST
    declaration: str = "real(8) :: p"
    internal: str = ""

    # The type of ``s``.
    result: str = "real(8)"

    def write_module(self) -> str:
        return _MODULE.format(
            statements=dedent(self.statements).replace("NEST\n", self.nest),
            declaration=self.declaration,
            internal=self.internal,
            result=self.result,
        )


class Outcome(NamedTuple):
    """What the preparation makes of a **Nest**."""

    # The loops over ``x`` that the host runs where no Entry does.
    loops: int

    # The scalars that each split names, and those of each reduction that
    # compiled.
    splits: list[list[str]]
    compiled: list[list[str]]

    entries: int


def _prepare(directory, case):
    return prepare_sources(
        directory,
        {"m.f90": case.write_module()},
        ("sweep::step",),
        minimum_nests=0,
    ).project


def _check(directory, case):
    """
    Check that a prepared program prints what the original does, and return what
    became of its **Nest**.
    """
    project = _prepare(directory, case)
    (rewritten,) = (directory / "prepared/rewritten").glob("*m.f90")
    text = rewritten.read_text()

    # Take the path that a reduction takes on the device.
    active = re.sub(
        r"!\$fort active\((fort_red\d+_now)\)", r"\1 = .true.", text
    )
    main = _MAIN.format(result=case.result)
    for name, source in [
        ("original", case.write_module()),
        ("rewritten", active),
    ]:
        printed = run_fortran_program(
            directory / name, [source], ["-fopenmp"], main=main
        )
        assert printed.split() == case.printed.split(), name

    records = project["reductions"]
    return Outcome(
        loops=len(re.findall(r"(?mi)^ *do i = 1, size\(x\)", text)),
        splits=[record["split"] for record in records if "split" in record],
        compiled=[
            record["variables"] for record in records if record.get("compiled")
        ],
        entries=project["selection"]["entries"],
    )


# Both halves compute ``p`` or ``q``, which a later statement reads.
_WHOLE = {
    "read after nest": Case("NEST\nz = p\n", "-3 2 3 -2 6  0 0 0 0 0  5 5"),
    "read inside time loop": Case(
        """\
        do trip = 1, 2
        NEST
          z = p
        end do
        """,
        "-2 3 4 -1 7  0 0 0 0 0  6 6",
    ),
    "lastprivate": Case(
        "NEST\nz = p\n",
        "-3 2 3 -2 6  0 0 0 0 0  5 5",
        nest=_NEST.replace(
            "!$fort reduction(max: s) private(i)",
            "!$omp parallel do reduction(max: s) lastprivate(p)",
        ),
    ),
    "update of other array": Case(
        "NEST\nz = p\n",
        "-4 1 2 -3 5  -3 2 3 -2 6  5 5",
        nest=_NEST.replace("x(i) = x", "y(i) = x"),
    ),
    "read by condition": Case(
        "NEST\nz = p\n",
        "-3 2 3 -2 6  0 0 0 0 0  5 5",
        nest=_NEST.replace("s = max(s, p)", "if (p > 1) s = max(s, x(i))"),
    ),
    "indirect read": Case(
        "NEST\nz = p\n",
        "-3 2 3 -2 6  0 0 0 0 0  5 6",
        nest=_NEST.replace("s = max(s, p)", "q = p + 1\n  s = max(s, q)"),
    ),
    "other branch sets": Case(
        """\
        if (k == 1) then
        NEST
        else
          p = 3
        end if
        z = p
        """,
        "-3 2 3 -2 6  0 0 0 0 0  5 5",
    ),
    # The rewrite takes no maximum of this type.
    "type without reduction": Case(
        "NEST\nz = p\n",
        "-3 2 3 -2 6  0 0 0 0 0  5 5",
        nest=_NEST.replace("max(s, p)", "max(s, int(x(i), 8))"),
        result="integer(8)",
    ),
}


@pytest.mark.parametrize("name", _WHOLE)
def test_nest_stays_whole_where_split_would_leave_both_halves_on_host(
    tmp_path, name
):
    assert _check(tmp_path, _WHOLE[name]) == Outcome(1, [], [], 0)


def test_report_says_why_reduction_would_stay_without_update(tmp_path):
    project = _prepare(tmp_path, _WHOLE["read after nest"])
    (record,) = project["reductions"]
    assert record["reason"] == (
        "p is read after the nest and no private clause names it"
    )


_SPLIT = {
    # The reduction needs no scalar, though the update computes ``p``.
    "reduction can leave": (
        Case(
            "NEST\nz = p\n",
            "-3 2 3 -2 6  0 0 0 0 0  5 5",
            nest=_NEST.replace("max(s, p)", "max(s, x(i))"),
        ),
        Outcome(2, [["s"]], [["s"]], 2),
    ),
    "update can leave": (
        Case(
            "NEST\n",
            "-3 2 3 -2 6  0 0 0 0 0  0 5",
            nest=_NEST.replace("max(s, p)", "max(s, int(x(i), 8))"),
            result="integer(8)",
        ),
        Outcome(2, [["s"]], [], 1),
    ),
    "set before read in time loop": (
        Case(
            """\
            do trip = 1, 2
            NEST
              p = 1
              z = p
            end do
            """,
            "-2 3 4 -1 7  0 0 0 0 0  1 6",
        ),
        Outcome(2, [["s"]], [["s"]], 3),
    ),
    "set before read and jump": (
        Case(
            """\
            NEST
            p = 1
            z = p
            if (k == 1) go to 10
            z = 2
            10 continue
            """,
            "-3 2 3 -2 6  0 0 0 0 0  1 5",
        ),
        Outcome(2, [["s"]], [["s"]], 3),
    ),
    "private clause": (
        Case(
            "NEST\nz = p\n",
            "-3 2 3 -2 6  0 0 0 0 0  5 5",
            nest=_NEST.replace("private(i)", "private(i, p)"),
        ),
        Outcome(2, [["s"]], [["s"]], 3),
    ),
    # The host restores the variable of a loop.
    "loop variable": (
        Case("NEST\nz = i\n", "-3 2 3 -2 6  0 0 0 0 0  6 5"),
        Outcome(2, [["s"]], [["s"]], 3),
    ),
}


@pytest.mark.parametrize("name", _SPLIT)
def test_nest_is_split_where_one_half_can_leave_host(tmp_path, name):
    case, outcome = _SPLIT[name]
    assert _check(tmp_path, case) == outcome


# Nothing shows that a later statement needs the value of ``p``.
_UNKNOWN = {
    "call": Case("NEST\ncall show(p)\n", "5  -3 2 3 -2 6  0 0 0 0 0  0 5"),
    "saved": Case(
        "NEST\n",
        "-3 2 3 -2 6  0 0 0 0 0  0 5",
        declaration="real(8), save :: p",
    ),
    "set by other name": Case(
        """\
        hook => clear
        NEST
        call hook()
        z = p
        """,
        "-3 2 3 -2 6  0 0 0 0 0  1 5",
        declaration="real(8) :: p; procedure(), pointer :: hook",
        internal=dedent("""\
            contains
            subroutine clear()
              p = 1
            end subroutine
            """),
    ),
}


@pytest.mark.parametrize("name", _UNKNOWN)
def test_nest_is_split_where_later_read_is_unknown(tmp_path, name):
    outcome = _check(tmp_path, _UNKNOWN[name])
    assert (outcome.loops, outcome.splits) == (2, [["s"]])
