"""
Statements that only OpenMP compiles, such as ``!$ y(1) = p``, count like any
other.

Each program is built with OpenMP, as every resident build is.
"""

import re
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.ir import CompilationError
from compiler.resident.configure import configure_sources
from compiler.tests.resident_application_support import (
    require_fortran,
    run_fortran_program,
)
from compiler.tests.resident_host_entries_support import run_routines

pytestmark = pytest.mark.native


class Case(NamedTuple):
    """The statements of a routine, with ``NEST`` in place of a **Nest**."""

    statements: str

    # How many Entries run.
    launches: int = 1

    declarations: str = ""


CASES = {
    "reads_value": Case(
        """\
        NEST
        !$ y(1) = p
        """,
        launches=0,
    ),
    "reads_array": Case("""\
        NEST
        !$ y(1) = x(2)
        """),
    "skips_other_value": Case(
        """\
        NEST
        !$ if (k == 2) then
        p = 3
        !$ end if
        y(1) = p
        """,
        launches=0,
    ),
    "sets_value": Case("""\
        NEST
        !$ p = 3; y(1) = p
        """),
    "condition_reads_array": Case("""\
        NEST
        if (k == 2) then
          y(1) = 1
        !$ else if (x(2) == 2) then
        !$   y(1) = 2
        end if
        """),
    "thread_number": Case(
        """\
        !$ y(1) = omp_get_thread_num() + 1
        NEST
        !$ y(2) = omp_get_thread_num() + 1
        """,
        declarations="!$ use omp_lib",
    ),
    "declares_last": Case(
        "NEST\n", declarations="integer :: n\n!$ include 'omp_lib.h'"
    ),
    "comment_after_statement": Case("""\
        NEST
        n = 1 !$ y(1) = p
        """),
    "comment_after_nest": Case("""\
        do i = 1, 5
          x(i) = x(i) + 1
        end do !$ y(1) = 3
        """),
    "comments": Case("""\
        NEST
        !$
        !$y(1) = p
        !!$ y(1) = p
        """),
}

MODULE = dedent("""\
    module m
    contains
    {}
    end module
    """)
ROUTINE = dedent("""\
    subroutine {name}(x, y, s, hist, k)
      {declarations}
      integer, intent(inout) :: x(:), y(:), s, hist(:)
      integer, intent(in) :: k
      integer :: i, p
    {statements}
    end subroutine
    """)
NEST = dedent("""\
    do i = 1, size(x)
      p = abs(x(i))
      x(i) = p + 1
    end do
    """)


def test_statement_counts_like_any_other(tmp_path, host_runtime):
    routines = "".join(
        ROUTINE.format(
            name=name,
            declarations=case.declarations,
            statements=dedent(case.statements).replace("NEST\n", NEST),
        )
        for name, case in CASES.items()
    )
    original, prepared, _ = run_routines(
        tmp_path,
        MODULE.format(routines),
        [*CASES],
        ("-fopenmp", *host_runtime),
    )
    assert prepared == {
        name: run._replace(launches=CASES[name].launches)
        for name, run in original.items()
    }


FORMS = dedent("""\
    program main
      implicit none
      integer :: n, k
      character(20) :: text
      n = 0
      k = 1
    !$& n = 100
      !$ n = n + 1
      !$\tn = n + 10
      !$n = 5
      n = n + 1; !$ n = 5
      n = n &
      !$ + 1000 &

      ! A comment.
      !$ & + 10000 &
      !$& + 100000 &
        + 0
      n = n &
      !$+ 100
      n = 2 * n !$ n = 7
      text = 'it''s !$ a&
      !$ &b&
      ! it's
      &c; d'; n = n + 1
      !$
      print *, n, text
      !$ print *, 'x &
      !$ &y'
    end program
    """)


class Configured(NamedTuple):
    text: str

    # The line of the source that each line of the text comes from.
    lines: list[int]


def _configure(directory: Path, text: str) -> Configured:
    """Preprocess a source text as the preparation does."""
    source = directory / "main.f90"
    source.write_text(text)
    record = configure_sources(
        [source], [], directory / "configured", fortran=require_fortran()
    )
    (configured,) = record["sources"]
    prepared = Path(configured["prepared"]["path"]).read_text()

    # The preprocessor puts empty lines ahead of the text.
    kept = prepared.lstrip("\n")
    places = configured["line_map"][len(prepared) - len(kept) :]
    return Configured(kept, [place.line for place in places])


def test_configured_source_is_what_gnu_fortran_compiles_with_openmp(tmp_path):
    text = _configure(tmp_path, FORMS).text
    assert run_fortran_program(tmp_path / "plain", [text]) == (
        run_fortran_program(tmp_path / "openmp", [FORMS], ["-fopenmp"])
    )


def test_statements_keep_their_lines_and_columns(tmp_path):
    text, lines = _configure(
        tmp_path,
        dedent("""\
            program main
              !$ integer :: n
              !$ n = 1; print *, n
              !$omp barrier
            end program
            """),
    )
    assert text == dedent("""\
        program main
             integer :: n
             n = 1
             print *, n
          !$omp barrier
        end program
        """)
    assert lines == [1, 2, 3, 3, 4, 5]


def test_message_names_line_that_parser_cannot_read(tmp_path):
    source = dedent("""\
        subroutine fill(d, n)
          integer :: n, i, d(n)
          !$ do concurrent (i = 1:n) shared(n, d)
          d(i) = 1
          !$ end do
        end subroutine
        """)
    place = re.escape(f"{tmp_path / 'main.f90'}:3")
    with pytest.raises(CompilationError, match=place + ".*do concurrent"):
        _configure(tmp_path, source)
