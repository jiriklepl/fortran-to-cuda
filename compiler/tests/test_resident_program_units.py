"""Routines outside modules are selected under prefixes of their own."""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.configure import configure_sources
from compiler.resident.reductions import lower_reductions
from compiler.scopes.resident_entries import export_resident_entries
from compiler.tests.resident_application_support import (
    RELAX,
    RELAX_SELECTION,
    find_fortran_compiler,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


def test_external_routine_is_prepared_like_module_routine(tmp_path):
    text = dedent("""\
            subroutine relax(a, b, n, total)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(n)
            real(8), intent(in) :: b(n)
            real(8), intent(out) :: total
            integer :: i
            !$omp parallel do
            do i = 2, n - 1
              a(i) = 0.5d0 * (b(i-1) + b(i+1))
            end do
            !$omp end parallel do
            total = 0
            !$omp parallel do reduction(+: total)
            do i = 1, n
              total = total + a(i)
            end do
            !$omp end parallel do
            end subroutine
            """)
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"legacy.f90": text}, ("$external::relax",), minimum_nests=4
    )

    # The stencil, and the three nests of the sum; the directives are gone as in
    # a module routine.
    assert prepared["selection"] == {"entries": 3, "nests": 4, "rejected": []}
    text = prepared_texts["legacy.f90"]
    assert "!$omp" not in text
    assert text.count("call resident_require(fort_device_run(") == 3
    assert [
        (row["routine"], row["compiled"]) for row in prepared["reductions"]
    ] == [("$external::relax", True)]


def test_passes_find_external_routines_and_named_main_programs():
    source = (RESIDENT / "program_units/named_main.f90").read_text()

    def list_routines_found(*patterns):
        return [
            record["routine"]
            for record in lower_reductions(source, patterns)[1]
        ]

    assert list_routines_found("$program::drive") == ["$program::drive"]
    assert list_routines_found("$program::drive::inside") == [
        "$program::drive::inside"
    ]
    assert list_routines_found("$external::*") == ["$external::apart"]
    assert list_routines_found("drive", "apart", "other::apart") == []


def test_main_program_with_its_time_loop_is_prepared(tmp_path):
    prepared, texts = prepare_sources(tmp_path, (RELAX,), RELAX_SELECTION)

    # Three initial assignments in one entry, the sweep, the three nests of each
    # maximum (in the program and in the external routine), the copy and the
    # scaling.
    assert prepared["selection"] == {"entries": 8, "nests": 12, "rejected": []}
    assert [
        (row["routine"], row["compiled"]) for row in prepared["reductions"]
    ] == [
        ("$external::damp", True),
        ("$program::relax", True),
    ]
    assert [
        (row["routine"], row["lowered"]) for row in prepared["array_statements"]
    ] == [
        ("$external::damp", True),
        *[("$program::relax", True)] * 4,
    ]

    # The directives before the output and the deallocation answer for the host
    # statements there.
    # The one cell that a plain statement sets inside the loop gets its access
    # generated.
    assert [
        (item["text"], item["arrays"], item["access"])
        for item in prepared["audit"]
    ] == [("u(n, n) = 0.5_rp * (u(n, n) + v(n - 1, n))", ["u", "v"], "arrays")]
    text = texts["relax.f90"]
    sweeps = text[
        text.index("do sweep = 1, sweeps") : text.index("open(newunit=unit")
    ]

    # The host runs the sweep loop; the nests in its body are entries.
    assert sweeps.count("call resident_require(fort_device_run(") >= 3
    statement = sweeps.index("u(n, n) = 0.5_rp * (u(n, n) + v(n-1, n))")
    cell = sweeps[
        sweeps.rindex("fort_host = resident%active", 0, statement) : statement
    ]

    # v is only read there; u is read and changed, so the host takes it before
    # the statement.
    assert cell.index("resident%held(v)") < cell.index(
        "call resident%host_takes([ &"
    )
    assert "call damp(u, n, top)" in sweeps

    # The binding in damp requires TARGET on the definition and its interface.
    assert text.count("TARGET :: a(") == 2
    assert "ALLOCATABLE, TARGET :: u" in text


def _configure_texts(directory, *texts):
    """Preprocess source texts without the empty lines that begin the copies."""
    sources = [
        directory / f"source{number}.f90" for number in range(len(texts))
    ]
    for source, text in zip(sources, texts, strict=True):
        source.write_text(text)
    record = configure_sources(
        sources, [], directory / "configured", fortran=require_fortran()
    )
    configured = [
        Path(item["prepared"]["path"]).read_text().lstrip("\n")
        for item in record["sources"]
    ]
    return configured, record


def test_unnamed_main_programs_get_names_that_no_source_uses(tmp_path):
    module = dedent("""\
        module m
        integer :: fort_main_1
        end module ! m
        """)
    program = dedent("""\
        ! Print a number.
        use m
        print *, 1; end
        """)
    texts, record = _configure_texts(tmp_path, module + program, program)
    assert texts == [
        before
        + dedent("""\
            program {name}
            ! Print a number.
            use m
            print *, 1
            end
            """).format(name=name)
        for before, name in ((module, "fort_main_2"), ("", "fort_main_3"))
    ]

    # The statement comes from the line it stands before.
    places = record["sources"][1]["line_map"][-5:]
    assert [place.line for place in places] == [1, 1, 2, 3, 3]


@pytest.mark.parametrize(
    "opening",
    [
        "!$ use omp_lib\nimplicit none\n",
        "!$ use omp_lib\n\nimplicit none\n",
        "!$omp parallel\nprint *, 1\n!$omp end parallel\n",
        "!$fort enter\nprint *, 1\n!$fort leave\n",
        "      print *, 1\n",
    ],
    ids=["conditional line", "blank line", "OpenMP", "residency", "indented"],
)
def test_program_statement_stands_before_first_line_of_program(
    tmp_path, opening
):
    (text,), _ = _configure_texts(tmp_path, opening + "end\n")
    opening = opening.replace("!$ ", "   ")
    indent = " " * (len(opening) - len(opening.lstrip()))
    assert text == f"{indent}program fort_main_1\n{opening}end\n"


def test_program_statement_stands_after_split_end_of_unit_before(tmp_path):
    module = dedent("""\
        module m
        end module &
        ! The name follows.
        m
        """)
    program = "! Print a number.\nprint *, 1\nend\n"
    (text,), _ = _configure_texts(tmp_path, module + program)
    assert text == f"{module}program fort_main_1\n{program}"


@pytest.mark.parametrize(
    "opening",
    [
        "include 'units.inc'\n",
        "!$ include 'units.inc'\n",
    ],
    ids=["INCLUDE", "conditional INCLUDE"],
)
def test_program_after_possible_units_stays_unnamed(tmp_path, opening):
    # The file may hold whole units, which end before the program.
    text = opening + "print *, 1\nend\n"
    assert _configure_texts(tmp_path, text)[0] == [text.replace("!$", "  ")]


def test_program_after_conditional_unit_gets_name(tmp_path):
    unit = "!$ subroutine report\n!$ end subroutine\n"
    program = "print *, 1\nend\n"
    (text,), _ = _configure_texts(tmp_path, unit + program)
    unit = unit.replace("!$", "  ")
    assert text == f"{unit}program fort_main_1\n{program}"


@pytest.mark.parametrize("ending", ["end program p", "end"])
def test_program_that_included_file_may_begin_stays_unnamed(tmp_path, ending):
    # The file may hold the PROGRAM statement, and go on to CONTAINS.
    text = dedent(f"""\
        include 'start.inc'
        subroutine report
        end
        {ending}
        """)
    assert _configure_texts(tmp_path, text)[0] == [text]


@pytest.mark.parametrize(
    "ending",
    [
        "end",
        "10 END PROGRAM ! done",
        "end pro&\n&gram",
        "en&\n&d",
        "print *, 1; &\n& end",
    ],
)
def test_unnamed_main_program_with_any_end_gets_name(tmp_path, ending):
    (text,), _ = _configure_texts(tmp_path, f"print *, 2\n{ending}\n")
    assert text.startswith("program fort_main_1\nprint *, 2\n")


def test_call_in_main_program_finds_its_routine(tmp_path):
    source = RESIDENT / "program_units/drive.f90"

    exported = export_resident_entries(
        [source], ["$program::drive"], tmp_path / "exported"
    )
    (call,) = (
        item
        for item in exported["host_statements"]
        if item["kind"] == "Call_Stmt"
    )

    # The routine only reads its array, so the call needs no more of it than a
    # call in a routine would.
    assert call["calls"] == ["helpers::show"]
    assert [(row["name"], row["access"]) for row in call["arrays"]] == [
        ("b", "read")
    ]


def test_accumulation_inside_loop_is_rewritten_only_where_its_order_is_stated():
    source = dedent("""\
        module sums
        contains
        subroutine rows(a, b, n, total)
        real(8), intent(in) :: a(:,:)
        real(8), intent(inout) :: b(:)
        integer, intent(in) :: n
        integer, intent(out) :: total
        integer :: i, j, count
        total = 0
        do j = 1, n
          count = 0
          do i = 1, n
            if (a(i,j) > 0) count = count + 1
          end do
          b(j) = count
          {marker}
          do i = 1, n
            if (a(i,j) < 0) total = total + 1
          end do
        end do
        end subroutine
        end module
        """)

    # Without a word from the source the outer loop may be a nest whose
    # iterations each count for themselves.
    text, records = lower_reductions(source.format(marker=""), ["sums::rows"])
    assert text == source.format(marker="")
    assert not any("tag" in record for record in records)
    text, records = lower_reductions(
        source.format(marker="!$fort reduction(+: total)"), ["sums::rows"]
    )
    assert [record["variables"] for record in records if "tag" in record] == [
        ["total"]
    ]

    # The count of a row stays the statement it was.
    assert "if (a(i,j) > 0) count = count + 1" in text
    assert "total = total + fort_red1_q1(fort_red1_slot)" in text
