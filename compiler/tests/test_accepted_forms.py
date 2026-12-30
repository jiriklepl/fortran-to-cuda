"""Preparation refuses Fortran outside the accepted forms before any rewrite."""

import re
import subprocess
import sys
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.ir import CompilationError
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

REFUSED = RESIDENT / "refused_routines"
WORK = REFUSED / "work.f90"

# `flow::advance` runs an **Entry**.
# `{module}`, `{declaration}` and `{statement}` add a form to the module or to
# `flow::other`.
FLOW = dedent("""\
    module flow
      implicit none
      {module}
    contains
      subroutine advance(a)
        real(8), intent(inout) :: a(:)
        integer :: i
        do i = 1, size(a)
          a(i) = 2*a(i)
        end do
      end subroutine
      subroutine other(x, n)
        real(8), intent(inout) :: x(:)
        integer, intent(in) :: n
        {declaration}
        {statement}
      end subroutine
    end module
    """)


class Form(NamedTuple):
    """A refused form, and how the message names it."""

    message: str

    # The text of the line that the message names.
    line: str

    module: str = ""
    declaration: str = ""
    statement: str = ""

    def write_source(self) -> str:
        return FLOW.format(
            module=self.module,
            declaration=self.declaration,
            statement=self.statement,
        )

    def find_line(self) -> int:
        lines = self.write_source().splitlines()
        return 1 + next(
            index for index, line in enumerate(lines) if self.line in line
        )


FINAL_TYPE = dedent("""\
    type :: handle
      integer :: id
    contains
      final :: close_handle
    end type""")

# These stop preparation wherever they stand.
SOURCE_FORMS = {
    "final": Form("a FINAL binding", "final ::", module=FINAL_TYPE),
    "common in module": Form(
        "COMMON", "common", module="real(8) :: c(4)\ncommon /shared/ c"
    ),
    "volatile in module": Form(
        "VOLATILE", "volatile", module="real(8), volatile :: c(4)"
    ),
    "equivalence in module": Form(
        "EQUIVALENCE outside a routine",
        "equivalence",
        module="integer :: c, d\nequivalence (c, d)",
    ),
    "include in type": Form(
        "an INCLUDE line in a derived type",
        "type :: t",
        module="type :: t\ninclude 'parts.inc'\nend type",
    ),
    "component coarray": Form(
        "a coarray",
        "codimension",
        module="type :: t\nreal, allocatable, codimension[:] :: a\nend type",
    ),
}

# A **Routine** with one of these is not selected or followed.
ROUTINE_FORMS = {
    "entry": Form("an ENTRY statement", "entry", statement="entry second(x)"),
    "goto": Form(
        "a branch to a label",
        "goto",
        statement="if (n > 1) goto 10\nx(1) = 1\n10 continue",
    ),
    "computed goto": Form(
        "a branch to a label",
        "go to",
        statement="go to (10, 20), n\n10 x(1) = 1\n20 continue",
    ),
    "arithmetic if": Form(
        "a branch to a label",
        "if (n)",
        statement="if (n) 10, 20, 20\n10 x(1) = 1\n20 continue",
    ),
    "error label": Form(
        "a branch to a label",
        "err=",
        statement="read (5, *, err=10) x(1)\n10 continue",
    ),
    "alternate return": Form(
        "a branch to a label",
        "call check",
        statement="call check(n, *10)\n10 continue",
    ),
    "return value": Form("a branch to a label", "return", statement="return n"),
    "common": Form(
        "COMMON", "common", declaration="real(8) :: c(4)\ncommon /shared/ c"
    ),
    "volatile attribute": Form(
        "VOLATILE", "volatile", declaration="integer, volatile :: c"
    ),
    "volatile statement": Form(
        "VOLATILE", "volatile", declaration="volatile x"
    ),
    "coarray": Form(
        "a coarray",
        "codimension",
        declaration="real, codimension[*], save :: c",
    ),
    "critical": Form(
        "a coarray",
        "critical",
        statement="critical\nx(1) = 1\nend critical",
    ),
    "assumed rank": Form(
        "assumed rank",
        "select rank",
        statement="select rank (x)\nrank (1)\nx(1) = 1\nend select",
    ),
    "unknown form": Form(
        "an unknown form (Type_Param_Name_List)",
        "type :: t(k)",
        declaration="type :: t(k)\ninteger, kind :: k\nend type",
    ),
}


# A build with OpenMP compiles these lines, which are comments otherwise.
HIDDEN_FORMS = {
    "final": Form(
        "a FINAL binding",
        "!$ final",
        module=FINAL_TYPE.replace("  final ::", "  !$ final ::"),
    ),
    "common": Form("COMMON", "!$ common", declaration="!$ common /shared/ c"),
    "volatile": Form(
        "VOLATILE", "!$ integer", declaration="!$ integer, volatile :: c"
    ),
    "entry": Form(
        "an ENTRY statement", "!$ entry", statement="!$ entry second(x)"
    ),
    "goto": Form(
        "a branch to a label",
        "!$ if",
        statement="!$ if (n > 1) go to 10\n10 continue",
    ),
}


@pytest.mark.parametrize("form", HIDDEN_FORMS.values(), ids=HIDDEN_FORMS)
def test_form_on_line_for_openmp_alone_stops_preparation(tmp_path, form):
    place = re.escape(f"flow.f90:{form.find_line()}: ")
    with pytest.raises(ValueError, match=f"{place}.*{re.escape(form.message)}"):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::other",)
        )


@pytest.mark.parametrize("form", SOURCE_FORMS.values(), ids=SOURCE_FORMS)
def test_form_stops_preparation_at_its_line(tmp_path, form):
    place = re.escape(f"flow.f90:{form.find_line()}: ")
    with pytest.raises(ValueError, match=f"{place}.*{re.escape(form.message)}"):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::advance",)
        )


@pytest.mark.parametrize("form", ROUTINE_FORMS.values(), ids=ROUTINE_FORMS)
def test_named_routine_with_refused_form_stops_preparation(tmp_path, form):
    place = re.escape(f"flow.f90:{form.find_line()}: flow::other")
    with pytest.raises(ValueError, match=f"{place}.*{re.escape(form.message)}"):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::other",)
        )


@pytest.mark.parametrize("form", ROUTINE_FORMS.values(), ids=ROUTINE_FORMS)
def test_pattern_leaves_out_and_reports_routine_with_refused_form(
    tmp_path, form
):
    report, texts = prepare_sources(
        tmp_path, {"flow.f90": form.write_source()}, ("flow::*",)
    )

    (refused,) = report["refused"]
    assert refused["routine"] == "flow::other"
    assert refused["line"] == form.find_line()
    assert refused["source"] == str(tmp_path / "flow.f90")
    assert form.message in refused["form"]
    assert report["selection"]["entries"] == 1

    # The refused **Routine** keeps its statements.
    for line in (form.declaration + form.statement).splitlines():
        assert line in texts["flow.f90"]


def test_whole_program_units_stop_preparation(tmp_path):
    accepted = FLOW.format(module="", declaration="", statement="")
    units = {
        "a submodule": "submodule (flow) impl\nend submodule\n",
        "a main program without a PROGRAM statement": "integer :: i\ni = 1\nend\n",
    }
    for number, (message, unit) in enumerate(units.items()):
        with pytest.raises(ValueError, match=rf"unit\.f90:1: .*{message}"):
            prepare_sources(
                tmp_path / str(number),
                {"flow.f90": accepted, "unit.f90": unit},
                ("flow::advance",),
            )


def test_separate_module_procedure_stops_preparation(tmp_path):
    source = dedent("""\
        module flow
          implicit none
          interface
            module subroutine set(a)
              real(8), intent(inout) :: a(:)
            end subroutine
          end interface
        contains
          module subroutine set(a)
            real(8), intent(inout) :: a(:)
            a = 1
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match=r"flow\.f90:9: .*a separate module procedure"
    ):
        prepare_sources(tmp_path, {"flow.f90": source}, ("flow::*",))


def test_accepted_forms_beside_refused_ones_are_prepared(tmp_path):
    # Labels that nothing branches to, and forms that only resemble others.
    report, _ = prepare_sources(
        tmp_path,
        {
            "flow.f90": FLOW.format(
                module=(
                    "type :: finalizer\ninteger :: final, entry\nend type\n"
                    "integer :: volatile, common"
                ),
                declaration=(
                    "integer :: i, goto\nreal(8) :: r\ninteger(8) :: b\n"
                    "equivalence (r, b)"
                ),
                statement=(
                    "goto = 1\ndo 10 i = 1, n\nx(i) = goto\n10 continue\n"
                    "write (6, 20) x(1)\n20 format (f8.3)\n"
                    "!$ goto = 2\n!$ call common(goto)\n!$ if (n > 2) volatile = 1"
                ),
            )
        },
        ("flow::*",),
    )
    assert report["refused"] == []


def test_calls_of_refused_routines_end_epoch(tmp_path):
    report, _ = prepare_sources(tmp_path, (WORK,), ("work::*", "fields::*"))

    assert {item["routine"] for item in report["refused"]} == {
        "legacy::first",
        "legacy::jump",
        "legacy::label_jump",
        "legacy::launch",
        "legacy::renew",
        "legacy::total",
    }
    assert {item["routine"]: item["access"] for item in report["audit"]} == {
        "work::apply": "leave",
        "work::by_binding": "leave",
        "work::by_entry": "leave",
        "work::by_function": "leave",
        "work::by_label": "leave",
        "work::by_name": "leave",
        "work::that_frees": "leave",
        "work::that_launches": "leave",
    }
    assert not any(name.startswith("legacy::") for name in report["followed"])


@pytest.mark.cuda
def test_refused_routines_between_entries_match_native(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (WORK,),
        {"main": REFUSED / "main.f90"},
        ("work::*", "fields::*"),
    )
    # Each call ends the stay, so only the Entries before it launch.
    # The one of `by_argument` stays on the host.
    check_queue_modes(binaries, "main", tmp_path, launches=7)


def test_stay_in_refused_routine_stops_preparation(tmp_path):
    form = Form(
        "a branch to a label",
        "goto",
        statement=(
            "!$fort enter\nif (n > 1) goto 10\ncall advance(x)\n10 continue"
        ),
    )
    with pytest.raises(
        CompilationError, match=r"a stay may be open in flow::other"
    ):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::advance",)
        )


def run_check(folder, *options):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler.resident.refusals",
            str(folder),
            "--fortran",
            require_fortran(),
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_command_lists_refused_forms_of_folder(tmp_path):
    goto = ROUTINE_FORMS["goto"]
    final = SOURCE_FORMS["final"]
    (tmp_path / "deep").mkdir()
    (tmp_path / "jump.f90").write_text(
        "#ifdef PAR\n#endif\n" + goto.write_source()
    )
    (tmp_path / "deep/final.F90").write_text(final.write_source())
    (tmp_path / "notes.txt").write_text("goto 10\n")

    result = run_check(tmp_path, "--jobs", "2")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        f"{tmp_path}/deep/final.F90:{final.find_line()}: a FINAL binding",
        f"{tmp_path}/jump.f90:{goto.find_line() + 2}:"
        " a branch to a label in flow::other",
        "2 refused forms in 2 sources",
    ]


def test_command_accepts_names_that_resemble_forms(tmp_path):
    (tmp_path / "cells.f90").write_text(
        dedent("""\
            module cells
              implicit none
              integer :: entry_count, common_size
            contains
              subroutine FinalizeCutCellData(final)
                logical, intent(in) :: final
                integer :: goto_label
                goto_label = 1
                if (final) entry_count = goto_label
              end subroutine
            end module
            """)
    )

    result = run_check(tmp_path)

    assert (result.returncode, result.stdout) == (
        0,
        "0 refused forms in 1 source\n",
    )


def test_command_names_source_that_does_not_parse(tmp_path):
    (tmp_path / "broken.f90").write_text("module m\nx = = 1\nend module\n")

    result = run_check(tmp_path)

    assert result.returncode == 2
    assert "broken.f90" in result.stderr
