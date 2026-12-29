"""
A scalar that a rewritten **Nest** computes in copies of its own keeps the
value that later statements read.
"""

import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.reductions import lower_reductions, lower_scattered_sums
from compiler.tests.resident_application_support import run_fortran_program

# Each **Nest** leaves 5 in ``p``.
MAXIMUM = """\
!$fort reduction(max: s) private(i)
do i = 1, size(x)
  p = abs(x(i))
  s = max(s, p)
end do
"""
HISTOGRAM = """\
!$fort reduction(+: hist) private(i)
do i = 1, size(x)
  p = abs(x(i))
  hist(p) = hist(p) + 1
end do
"""


def _write_program(
    statements,
    *,
    nest=MAXIMUM,
    declarations="integer :: p",
    contained="",
    calls=1,
):
    """
    Write a program that calls a **Routine** of ``statements``, where ``NEST``
    stands for the **Nest**, and prints ``y``, ``s`` and ``hist``.
    """
    return dedent("""\
        module later
        implicit none
        contains
        subroutine work(x, y, s, hist, k, line)
        integer, intent(in) :: x(:), k
        integer, intent(inout) :: y, s, hist(:)
        character(*), intent(in) :: line
        integer :: i, trip, n, q
        {declarations}
        {statements}
        contains
        {contained}
        end subroutine
        subroutine leave(*)
        return 1
        end subroutine
        end module
        program main
        use later
        implicit none
        integer :: y, s, hist(5), k
        y = 0
        s = 0
        hist = 0
        do k = 1, {calls}
          call work([-4, 1, 2, -3, 5], y, s, hist, k, '7')
        end do
        print *, y, s, hist
        end program
        """).format(
        declarations=dedent(declarations),
        statements=dedent(statements).replace("NEST\n", nest),
        contained=dedent(contained),
        calls=calls,
    )


class Printed(NamedTuple):
    """What a program of ``_write_program`` prints."""

    y: int
    s: int
    hist: list[int]


def _expect(nest, *, y, runs=1):
    """Give what a program prints once its **Nest** ran ``runs`` times."""
    if nest == HISTOGRAM:
        return Printed(y, 0, [runs] * 5)
    return Printed(y, 5, [0] * 5)


def _run(directory, text):
    y, s, *hist = map(
        int,
        run_fortran_program(
            directory, [text], ["-O0", "-ffree-line-length-none"]
        ).split(),
    )
    return Printed(y, s, hist)


def _rewrite(source):
    """
    Rewrite the **Nests** of ``work``, and list the variables they accumulate.
    """
    text, sums = lower_scattered_sums(source, ["later::work"])
    text, reductions = lower_reductions(text, ["later::work"])
    accumulated = [name for record in sums for name in record["arrays"]]
    accumulated += [
        name for record in reductions for name in record.get("variables", ())
    ]

    # Take the path of a program that keeps values on the device.
    active = re.sub(
        r"!\$fort active\((fort_red\d+_now)\)", r"\1 = .true.", text
    )
    return active, accumulated


def _run_both(directory, source):
    """
    Run a program as it is and with its **Nests** rewritten.

    Returns what both print, and the variables that the rewritten **Nests**
    accumulate.
    """
    text, accumulated = _rewrite(source)
    printed = _run(directory / "original", source)
    assert _run(directory / "rewritten", text) == printed
    return printed, accumulated


@pytest.mark.parametrize(
    ("statements", "runs"),
    [
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              NEST
            end do
            """,
            2,
            id="counted-loop",
        ),
        pytest.param(
            """\
            n = 0
            do while (p == 0 .and. n < 2)
              n = n + 1
              y = 6 - n
              NEST
            end do
            """,
            1,
            id="condition-around-nest",
        ),
        pytest.param(
            """\
            NEST
            do while (p > 0)
              y = 5
              exit
            end do
            """,
            1,
            id="condition-after-nest",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            NEST
            trip = trip + 1
            if (trip < 2) goto 10
            """,
            2,
            id="goto-back",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            NEST
            trip = trip + 1
            goto (10, 20), trip
            20 continue
            """,
            2,
            id="computed-goto-back",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            NEST
            trip = trip + 1
            if (trip - 2) 10, 20, 20
            20 continue
            """,
            2,
            id="arithmetic-if-back",
        ),
        pytest.param(
            """\
            trip = 0
            10 trip = trip + 1
            if (trip == 2) goto 20
            p = 3
            20 y = p
            NEST
            if (trip < 2) goto 10
            """,
            2,
            id="goto-over-assignment",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              if (trip == 2) goto 10
              p = 3
              10 y = p
              NEST
            end do
            """,
            2,
            id="goto-over-assignment-in-loop",
        ),
        pytest.param(
            """\
            pick: if (k == 1) then
              NEST
              if (s == 5 .or. hist(5) == 1) exit pick
              p = 1
            end if pick
            y = p
            """,
            1,
            id="exit-from-if-around-nest",
        ),
        pytest.param(
            """\
            pick: block
              NEST
              if (k == 1) exit pick
              p = 1
            end block pick
            y = p
            """,
            1,
            id="exit-from-block-around-nest",
        ),
        pytest.param(
            """\
            NEST
            pick: if (k == 1) then
              if (size(x) == 5) exit pick
              p = 1
            else
              p = 2
            end if pick
            y = p
            """,
            1,
            id="exit-from-if-after-nest",
        ),
        pytest.param(
            """\
            NEST
            read (line, *, end=10) n, n
            p = 3
            10 y = p
            """,
            1,
            id="end-of-file-over-assignment",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            trip = trip + 1
            if (trip == 2) return
            NEST
            read (line, *, end=10) n, n
            """,
            1,
            id="end-of-file-back",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            trip = trip + 1
            if (trip == 2) return
            NEST
            call leave(*10)
            """,
            1,
            id="alternate-return-back",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              select case (trip)
              case (1)
                p = 3
              end select
              y = p
              NEST
            end do
            """,
            2,
            id="case-without-default",
        ),
        pytest.param(
            """\
            if (k == 1) then
              NEST
            else
              p = 3
            end if
            y = p
            """,
            1,
            id="other-branch-sets",
        ),
    ],
)
@pytest.mark.parametrize(
    "nest", [MAXIMUM, HISTOGRAM], ids=["maximum", "histogram"]
)
def test_nest_leaves_scalar_for_later_read(tmp_path, statements, runs, nest):
    source = _write_program("p = 0\n" + dedent(statements), nest=nest)
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(nest, y=5, runs=runs)
    assert not accumulated


@pytest.mark.parametrize(
    "statements",
    [
        pytest.param(
            """\
            do trip = 1, 2
              y = p
              NEST
            end do
            """,
            id="counted-loop",
        ),
        pytest.param(
            """\
            trip = 0
            10 y = p
            NEST
            trip = trip + 1
            if (trip < 2) goto 10
            """,
            id="goto-back",
        ),
        pytest.param(
            """\
            trip = 0
            10 trip = trip + 1
            if (trip == 2) goto 20
            p = 3
            20 y = p
            NEST
            if (trip < 2) goto 10
            """,
            id="goto-over-assignment",
        ),
    ],
)
def test_nest_without_directive_leaves_scalar_for_later_read(
    tmp_path, statements
):
    _, unmarked = MAXIMUM.split("\n", 1)
    source = _write_program("p = 0\n" + dedent(statements), nest=unmarked)
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated


@pytest.mark.parametrize(
    "statements",
    [
        pytest.param(
            """\
            do trip = 1, 2
              p = 3
              y = p
              NEST
            end do
            """,
            id="each-trip",
        ),
        pytest.param(
            """\
            trip = 0
            10 p = 3
            y = p
            NEST
            trip = trip + 1
            if (trip < 2) goto 10
            """,
            id="after-label",
        ),
        pytest.param(
            """\
            NEST
            NEST
            p = 3
            y = p
            """,
            id="straight-line",
        ),
        pytest.param(
            """\
            do trip = 1, 2
              if (trip == 1) then
                p = 3
              else
                p = 4 - k
              end if
              y = p
              NEST
            end do
            """,
            id="each-branch",
        ),
    ],
)
@pytest.mark.parametrize(
    "nest", [MAXIMUM, HISTOGRAM], ids=["maximum", "histogram"]
)
def test_assignment_before_each_read_frees_scalar(tmp_path, statements, nest):
    source = _write_program("p = 0\n" + dedent(statements), nest=nest)
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(nest, y=3, runs=2)
    assert set(accumulated) == {"s" if nest == MAXIMUM else "hist"}
