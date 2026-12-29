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
        contained=contained,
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


def _activate(text):
    """Take the path of a program that keeps values on the device."""
    return re.sub(r"!\$fort active\((fort_red\d+_now)\)", r"\1 = .true.", text)


def _rewrite(source):
    """
    Rewrite the **Nests** of a program, and list the variables they accumulate.
    """
    text, sums = lower_scattered_sums(source, ["later::*"])
    text, reductions = lower_reductions(text, ["later::*"])
    accumulated = [name for record in sums for name in record["arrays"]]
    accumulated += [
        name for record in reductions for name in record.get("variables", ())
    ]
    return _activate(text), accumulated


def _is_freed_by_clause(source):
    """Tell whether the clause ``private(p)`` lets every **Nest** change."""
    _, accumulated = _rewrite(source.replace("private(i)", "private(i, p)"))
    return len(accumulated) == source.count("private(i)")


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
    assert _is_freed_by_clause(source)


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


class Case(NamedTuple):
    """What ``_write_program`` puts into a program."""

    statements: str
    declarations: str = "integer :: p"
    contained: str = ""


_SHOW = dedent("""\
    subroutine show()
    y = p
    end subroutine
    """)
_LOOK = dedent("""\
    integer function look()
    look = p
    end function
    """)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                call show()
                """,
                contained=_SHOW,
            ),
            id="subroutine",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                y = look()
                """,
                contained=_LOOK,
            ),
            id="function",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                y = scale(1)
                """,
                contained=dedent("""\
                    integer function scale(z)
                    integer, intent(in) :: z
                    scale = z * p
                    end function
                    """),
            ),
            id="intrinsic-name",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                call pass()
                """,
                contained=dedent("""\
                    subroutine pass()
                    call show()
                    end subroutine
                    subroutine show()
                    y = p
                    end subroutine
                    """),
            ),
            id="through-other-routine",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                call pass()
                """,
                contained=dedent("""\
                    subroutine pass()
                    y = look()
                    end subroutine
                    integer function look()
                    look = p
                    end function
                    """),
            ),
            id="through-function-without-arguments",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                do trip = 1, 2
                  call show()
                  NEST
                end do
                """,
                contained=_SHOW,
            ),
            id="next-trip",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                run => show
                NEST
                call run()
                """,
                declarations="""\
                integer :: p
                procedure(), pointer :: run
                """,
                contained=_SHOW,
            ),
            id="pointer",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                call put()
                """,
                declarations="""\
                integer :: p
                interface put
                  procedure show
                end interface
                """,
                contained=_SHOW,
            ),
            id="generic-name",
        ),
    ],
)
def test_called_routine_reads_scalar(tmp_path, case):
    source = _write_program(**case._asdict())
    printed, accumulated = _run_both(tmp_path, source)
    assert printed.y == 5
    assert printed.s == 5
    assert not accumulated
    assert _is_freed_by_clause(source)


def test_statement_function_reads_scalar(tmp_path):
    source = _write_program(
        """\
        twice(z) = 2 * z * p
        p = 0
        NEST
        y = twice(1) - 5
        """,
        declarations="integer :: p, twice, z",
    )
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated


@pytest.mark.parametrize(
    "declarations",
    [
        "integer :: p = 0",
        "integer, save :: p = 0",
        "integer :: p; data p /0/",
        "integer :: p; save",
        "integer :: p; save :: p",
    ],
)
def test_next_call_reads_saved_scalar(tmp_path, declarations):
    source = _write_program(
        """\
        if (k == 1) p = 0
        y = p
        NEST
        """,
        declarations=declarations,
        calls=2,
    )
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated
    assert _is_freed_by_clause(source)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                y = q
                """,
                declarations="""\
                integer :: p
                equivalence (p, q)
                """,
            ),
            id="equivalence",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                call show()
                """,
                declarations="""\
                integer :: p
                common /shared/ p
                """,
                contained=dedent("""\
                    subroutine show()
                    integer :: r
                    common /shared/ r
                    y = r
                    end subroutine
                    """),
            ),
            id="common",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                r => p
                NEST
                y = r
                """,
                declarations="""\
                integer, target :: p
                integer, pointer :: r
                """,
            ),
            id="target",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                r => p
                NEST
                y = r
                """,
                declarations="""\
                integer :: p
                integer, pointer :: r
                target :: p
                """,
            ),
            id="target-statement",
        ),
        pytest.param(
            Case(
                """\
                r = 0
                p => r
                NEST
                y = r
                """,
                declarations="""\
                integer, target :: r
                integer, pointer :: p
                """,
            ),
            id="pointer",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                write (text, nml=group)
                if (any(index(text, '5') > 0)) y = 5
                """,
                declarations="""\
                integer :: p
                character(40) :: text(3)
                namelist /group/ p
                """,
            ),
            id="namelist",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                associate (r => p)
                  NEST
                  y = r
                end associate
                """,
            ),
            id="associate-around-nest",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                associate (r => p)
                  y = r
                end associate
                """,
            ),
            id="associate-after-nest",
        ),
        pytest.param(
            Case(
                """\
                p = 0
                NEST
                associate (r => p)
                  associate (t => r + 0)
                    r = 3
                    y = t
                  end associate
                end associate
                """,
            ),
            id="associate-expression",
        ),
        pytest.param(
            Case(
                """\
                q = 0
                associate (p => q)
                  NEST
                end associate
                y = q
                """,
            ),
            id="associate-name-in-nest",
        ),
    ],
)
def test_other_name_reads_scalar(tmp_path, case):
    source = _write_program(**case._asdict())
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated
    assert _is_freed_by_clause(source)


@pytest.mark.parametrize(
    "statements",
    [
        pytest.param(
            """\
            block
              integer :: p
              p = 3
            end block
            """,
            id="block",
        ),
        pytest.param(
            """\
            block
              use elsewhere
              p = 3
            end block
            """,
            id="block-with-unseen-module",
        ),
        pytest.param(
            """\
            associate (p => q)
              p = 3
            end associate
            """,
            id="associate",
        ),
    ],
)
def test_assignment_to_other_variable_of_same_name_protects_no_read(
    tmp_path, statements
):
    # The rewrite does not get to see this module.
    elsewhere = dedent("""\
        module elsewhere
        integer :: p
        end module
        """)
    source = _write_program("p = 0\nNEST\n" + dedent(statements) + "y = p\n")
    text, accumulated = _rewrite(source)
    printed = _run(tmp_path / "original", elsewhere + source)
    assert printed == _run(tmp_path / "rewritten", elsewhere + text)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated


def test_function_called_in_nest_reads_scalar(tmp_path):
    source = _write_program(
        "p = 0\nNEST\ny = 5\n",
        nest=MAXIMUM.replace("max(s, p)", "max(s, look())"),
        contained=_LOOK,
    )
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case(
                """\
                NEST
                block
                  integer :: p
                  p = 3
                  y = p
                end block
                """,
            ),
            id="block-declares-name",
        ),
        pytest.param(
            Case(
                """\
                q = 3
                NEST
                associate (p => q)
                  y = p
                end associate
                """,
            ),
            id="associate-gives-name",
        ),
        pytest.param(
            Case(
                """\
                NEST
                associate (r => p)
                  r = 3
                  y = p
                end associate
                """,
            ),
            id="associate-name-assigned",
        ),
        pytest.param(
            Case(
                """\
                p = 3
                call show()
                NEST
                """,
                contained=_SHOW,
            ),
            id="call-before-nest",
        ),
        pytest.param(
            Case(
                """\
                NEST
                call show()
                """,
                contained=dedent("""\
                    subroutine show()
                    integer :: p
                    p = 3
                    y = p
                    end subroutine
                    """),
            ),
            id="internal-routine-declares-name",
        ),
        pytest.param(
            Case(
                """\
                NEST
                p = 3
                y = p
                """,
                declarations="""\
                integer :: p, count = 0
                save :: count
                """,
            ),
            id="other-saved-variable",
        ),
        pytest.param(
            Case(
                """\
                p = 3
                write (text, nml=group)
                NEST
                y = 3
                """,
                declarations="""\
                integer :: p
                character(40) :: text(3)
                namelist /group/ p
                """,
            ),
            id="namelist-before-nest",
        ),
    ],
)
def test_scalar_without_later_read_is_free(tmp_path, case):
    source = _write_program(**case._asdict())
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=3)
    assert accumulated == ["s"]


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case("call search()\n", contained="@SEARCH@"), id="host-variable"
        ),
        pytest.param(
            Case(
                """\
                associate (p => q)
                NEST
                end associate
                """
            ),
            id="associate-name",
        ),
    ],
)
def test_clause_frees_no_scalar_that_next_iteration_reads(tmp_path, case):
    nest = dedent("""\
        !$fort reduction(max: s) private(i, p)
        do i = 1, size(x)
          s = max(s, p)
          p = abs(x(i))
        end do
        """)
    search = f"subroutine search()\n{nest}end subroutine"
    source = _write_program(
        "p = 3\nq = 4\n" + dedent(case.statements),
        nest=nest,
        contained=case.contained.replace("@SEARCH@", search),
    )
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == Printed(y=0, s=4, hist=[0] * 5)
    assert not accumulated


def test_main_program_has_no_next_call(tmp_path):
    source = dedent("""\
        program main
        implicit none
        integer :: x(5) = [-4, 1, 2, -3, 5], i, s = 0
        integer :: p = 0
        save
        {nest}
        print *, 0, s, [0, 0, 0, 0, 0]
        end program
        """).format(nest=MAXIMUM)
    text, records = lower_reductions(source, ["$program::main"])
    (record,) = records
    assert record.get("variables") == ["s"]
    printed = _run(tmp_path / "rewritten", _activate(text))
    assert printed == _run(tmp_path / "original", source)
    assert printed == _expect(MAXIMUM, y=0)


def test_caller_reads_dummy_argument_of_entry_statement(tmp_path):
    source = dedent("""\
        module later
        implicit none
        contains
        subroutine work(x, s)
        integer, intent(in) :: x(:)
        integer, intent(inout) :: s
        integer :: i, p
        entry reach(x, s, p)
        {nest}
        end subroutine
        end module
        program main
        use later
        implicit none
        integer :: y, s
        y = 0
        s = 0
        call reach([-4, 1, 2, -3, 5], s, y)
        print *, y, s, 0, 0, 0, 0, 0
        end program
        """).format(nest=MAXIMUM)
    printed, accumulated = _run_both(tmp_path, source)
    assert printed == _expect(MAXIMUM, y=5)
    assert not accumulated
