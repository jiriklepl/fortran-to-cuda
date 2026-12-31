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
    prepare_sources,
    require_fortran,
    run_fortran_program,
)
from compiler.tests.resident_host_entries_support import (
    run_routines,
    write_module,
    write_nest,
    write_routine,
)

pytestmark = pytest.mark.native


class Case(NamedTuple):
    """The statements of a routine, with ``PLAIN`` in place of a **Nest**."""

    statements: str

    # How many Entries run.
    launches: int = 1

    declarations: str = "integer :: p"


CASES = {
    "reads_value": Case(
        """\
        PLAIN
        !$ y(1) = p
        """,
        launches=0,
    ),
    "reads_array": Case("""\
        PLAIN
        !$ y(1) = x(2)
        """),
    "skips_other_value": Case(
        """\
        PLAIN
        !$ if (k == 2) then
        p = 3
        !$ end if
        y(1) = p
        """,
        launches=0,
    ),
    "exits_construct": Case(
        """\
        part: associate (next => k)
          PLAIN
          !$ if (k == 1) exit part
          p = 3
        end associate part
        y(1) = p
        """,
        launches=0,
    ),
    "sets_value": Case("""\
        PLAIN
        !$ p = 3; y(1) = p
        """),
    "condition_reads_array": Case("""\
        PLAIN
        if (k == 2) then
          y(1) = 1
        !$ else if (x(2) == 2) then
        !$   y(1) = 2
        end if
        """),
    "thread_number": Case(
        """\
        !$ y(1) = omp_get_thread_num() + 1
        PLAIN
        !$ y(2) = omp_get_thread_num() + 1
        """,
        declarations="""\
        !$ use omp_lib
        integer :: p
        """,
    ),
    "comment_after_statement": Case("""\
        PLAIN
        n = 1 !$ y(1) = p
        """),
    "comment_after_nest": Case("""\
        do i = 1, 5
          x(i) = x(i) + 1
        end do !$ y(1) = 3
        """),
    "comments": Case("""\
        PLAIN
        !$
        !$y(1) = p
        !!$ y(1) = p
        """),
}


def test_statement_counts_like_any_other(tmp_path, host_runtime):
    routines = "".join(
        write_routine(
            name,
            dedent(case.statements).replace("PLAIN\n", write_nest("PLAIN")),
            case.declarations,
        )
        for name, case in CASES.items()
    )
    original, prepared, _ = run_routines(
        tmp_path,
        write_module(routines),
        [*CASES],
        ("-fopenmp", *host_runtime),
    )
    assert prepared == {
        name: run._replace(launches=CASES[name].launches)
        for name, run in original.items()
    }


def test_line_of_rewrite_counts_like_any_other(tmp_path):
    text = write_module(
        write_routine("step", write_nest("PLAIN") + "! Read.\n")
    )
    prepared, texts = prepare_sources(
        tmp_path,
        {"m.f90": text},
        ("m::step",),
        minimum_nests=0,
        project_options={
            "rewrites": {
                tmp_path / "m.f90": (
                    lambda text: text.replace("! Read.", "!$ y(1) = p"),
                )
            }
        },
    )
    assert "!$ y(1)" not in texts["m.f90"]
    assert prepared["entries"] == []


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
