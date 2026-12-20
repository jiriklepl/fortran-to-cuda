"""
Host code that runs while a stay is open is looked at, wherever the stay was
opened: in the source or by an edit, in the routine that runs it or in one
that it calls.
"""

import json
import os
import re
import subprocess
from typing import NamedTuple

import pytest

from compiler.resident.directives import find_stay_holders
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT, resolve_source

WORK_SOURCE = RESIDENT / "stays/work/work.f90"
WORK = WORK_SOURCE.read_text()

MAIN_SOURCE = RESIDENT / "stays/work/main.f90"
MAIN = MAIN_SOURCE.read_text()


def test_directives_identify_routines_opening_stay():
    stays = find_stay_holders(
        [
            WORK,
            MAIN.replace(
                "allocate(x(100))\n", "allocate(x(100))\n!$fort stay\n"
            ),
        ]
    )
    assert stays.entering == {"work::step"}
    assert stays.staying == {"$program::main"}


class _Finding(NamedTuple):
    """What the audit says of one statement of host code."""

    # The procedure the statement stands in, such as `$program::main`.
    procedure: str

    # "arrays" where it takes arrays from the device, "publish" where it
    # brings every value back, "leave" where it ends the stay.
    access: str

    arrays: list[str]


def _audit_host_code(tmp_path, work, main, **options):
    """
    Prepare the module `work` and the program `main`, and read the audit.

    `work::scale` is selected, and `options` go to the project.
    The findings are keyed by the text of their statement, such as
    `x(1 : 50) = x(1 : 50) + 1`.
    """
    module = resolve_source(work, tmp_path / "work.f90")
    source = resolve_source(main, tmp_path / "main.f90")
    prepared = prepare(
        ResidentProject(
            (module, source), Selection(("work::scale",)), **options
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    return {
        item["text"].strip(): _Finding(
            item["procedure"],
            item["access"],
            item["arrays"],
        )
        for item in prepared["audit"]
    }


def test_host_code_of_caller_runs_in_stay_its_callee_opened(tmp_path):
    audit = _audit_host_code(tmp_path, WORK_SOURCE, MAIN_SOURCE)

    # The caller hands x to a call in which entries run: x may be on the device
    # when its statement runs.
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_runs_in_stay_that_edit_opens(tmp_path):
    def insert_enter_directive(texts):
        return {
            path: text.replace(
                "call scale(x, n)", "!$fort enter\ncall scale(x, n)"
            )
            for path, text in texts.items()
            if "call scale(x, n)" in text
        }

    audit = _audit_host_code(
        tmp_path,
        WORK.replace("!$fort enter\n", ""),
        MAIN_SOURCE,
        edit=insert_enter_directive,
    )
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_outside_every_stay_is_not_looked_at(tmp_path):
    work = WORK.replace("!$fort enter\n", "")
    audit = _audit_host_code(
        tmp_path,
        work,
        MAIN.replace("!$fort leave\n", "").replace("!$fort close\n", ""),
    )
    assert audit == {}


@pytest.mark.cuda
def test_host_code_in_stay_opened_by_callee_sees_and_leaves_newest_values(
    tmp_path,
    resident_builder,
):
    module, source = WORK_SOURCE, MAIN_SOURCE
    project = ResidentProject(
        (module, source), Selection(("work::scale",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 3
    )


REACHED = RESIDENT / "stays/grid.f90"


def test_selection_reaches_all_routines_called_by_selected_routine(tmp_path):
    source = REACHED
    named = prepare(
        ResidentProject((source,), Selection(("grid::step",))),
        tmp_path / "named",
        fortran=require_fortran(),
    )
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("step",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )

    # Named alone, step compiles its own nest; relax and smooth are followed,
    # and their nests stay on the host.
    assert (named["selection"]["entries"], named["followed"]) == (
        1,
        ["grid::relax", "grid::smooth"],
    )

    # Reached from step, relax and what it calls are selected: smooth's carried
    # loop is rejected where it stands.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert [item["procedure"] for item in reached["selection"]["rejected"]] == [
        "grid::smooth"
    ]

    # A loop of the root calls relax: relax launches entries once selected, so
    # the loop holds them, and relax and smooth are selected.
    staged = prepare(
        ResidentProject((source,), Selection((), reach=("stages",))),
        tmp_path / "staged",
        fortran=require_fortran(),
    )
    assert (staged["selection"]["entries"], staged["followed"]) == (1, [])

    # The loop of the root runs around relax's entries on the host.
    assert sorted(
        item["procedure"] for item in staged["selection"]["rejected"]
    ) == ["grid::smooth", "grid::stages"]


SUMS = RESIDENT / "stays/sums/sums.f90"

# A routine the selection does not reach, whose threads call add.
TALLY = RESIDENT / "stays/sums/tally.f90"

SUMS_MAIN = RESIDENT / "stays/sums/main.f90"


def _find_routine_text(text, name):
    """Find the subroutine `name` in `text`, without its `end subroutine`."""
    return text[
        text.index(f"subroutine {name}") : text.index(
            "end subroutine", text.index(f"subroutine {name}")
        )
    ]


def test_selection_reaches_into_what_threads_of_construct_it_reaches_call(
    tmp_path,
):
    source = SUMS
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/sums.f90").read_text()

    # stage is selected, so one thread runs its construct; add, which only stage
    # calls, is selected with it and its loop is an entry.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert "!$omp" not in _find_routine_text(text, "stage")
    assert "!$omp" not in _find_routine_text(text, "add")


def test_selection_leaves_to_threads_what_threads_elsewhere_call(tmp_path):
    source, other = SUMS, TALLY
    reached = prepare(
        ResidentProject((source, other), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/sums.f90").read_text()

    # The threads of count call add too: add keeps its directive, and its loop
    # stays theirs.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in _find_routine_text(text, "add")


def test_selection_leaves_to_its_team_what_asks_which_thread_runs_it(
    tmp_path,
):
    source = RESIDENT / "stays/noise.f90"
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/noise.f90").read_text()

    # One thread would compute what stir computes with the thread numbers of a
    # team: stir, and mix, whose construct runs it, keep their directives, and
    # only advance's loop is an entry.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in _find_routine_text(text, "stir")
    assert "!$omp parallel" in _find_routine_text(text, "mix")


def test_component_arguments_select_specific_routine_for_generic_call(
    tmp_path,
):
    source = RESIDENT / "stays/planes.f90"
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/planes.f90").read_text()

    # The team of generator_step calls set_2d, which keeps its directive;
    # set_3d, which advance calls, is an entry.
    assert reached["selection"]["entries"] == 1
    assert "!$omp parallel do" in _find_routine_text(text, "set_2d")
    assert "!$omp" not in _find_routine_text(text, "set_3d")


def test_selection_reaches_what_it_calls_where_entries_run_wherever_else_it_is_called(
    tmp_path,
):
    source = RESIDENT / "stays/points.f90"
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )

    # advance calls clear where entries may run: clear is selected, and its loop
    # is an entry.
    # That the loop of weigh calls it too, as host code, changes nothing about
    # that.
    assert (reached["selection"]["entries"], reached["followed"]) == (1, [])


FRAMES = RESIDENT / "stays/frames/frames.f90"


def test_selection_reaches_what_loop_over_objects_calls_of_each(tmp_path):
    source = FRAMES
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/frames.f90").read_text()

    # The loop of save_frames runs as often as there are frames, not as the
    # field is large: frame_save is selected, and asks for the field only where
    # a frame is due.
    assert reached["selection"]["entries"] == 1
    assert "resident" not in _find_routine_text(text, "save_frames")
    saving = _find_routine_text(text, "frame_save")
    assert (
        saving.index("if (due > this%written)")
        < saving.index("resident%observe")
        < saving.index("sum(field)")
    )


FRAMES_MAIN = RESIDENT / "stays/frames/main.f90"


@pytest.mark.cuda
def test_field_comes_back_only_for_frames_that_are_due(
    tmp_path, resident_builder
):
    module, source = FRAMES, FRAMES_MAIN
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]

    # Of four steps, the second and the fourth save a frame: the field comes
    # back for those alone.
    # When the stay is left, the host holds its newest values already.
    assert (
        sum(
            line.startswith("FORT_SCOPED download ")
            for line in trace.splitlines()
        )
        == 2
    )


# Writers as ELMM's frames are: each fills a buffer of its own and hands it to a
# routine that C may call as well, on a thread of its own, and keeps the times
# of what it wrote in a series that grows by a copy.
WRITERS = RESIDENT / "stays/writers/writers.f90"

WRITERS_MAIN = RESIDENT / "stays/writers/main.f90"


def test_writers_that_save_now_and_then_keep_stay_open(tmp_path):
    source = WRITERS
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/writers.f90").read_text()

    # Nothing a writer does ends the stay: the calls it makes come to no entry.
    assert [
        finding["text"]
        for finding in reached["audit"]
        if finding["access"] == "leave"
    ] == []
    assert "resident" not in _find_routine_text(text, "save_all")

    # C may call write_sums, on a thread of its own: it is not selected, and
    # nothing in it asks the domain.
    assert "resident" not in _find_routine_text(text, "write_sums")


def test_selection_leaves_to_host_what_c_may_call(tmp_path):
    source = RESIDENT / "stays/reports.f90"
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )
    text = (tmp_path / "reached/sources/reports.f90").read_text()

    # C may call report on a thread of its own, at any time: it is not selected,
    # and nothing in it asks the domain.
    # Its call from advance gets the array report reads.
    assert "resident" not in _find_routine_text(text, "report")
    assert [
        (finding["text"], finding["arrays"]) for finding in reached["audit"]
    ] == [("CALL report", ["a"])]


@pytest.mark.cuda
def test_writers_bring_back_what_they_write_when_they_write_it(
    tmp_path, resident_builder
):
    module, source = WRITERS, WRITERS_MAIN
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    lines = trace.splitlines()

    # The stay is entered once and stays open through every step: its storage
    # has one generation.
    assert (
        max(int(value) for value in re.findall(r"\bgeneration=(\d+)", trace))
        == 1
    )

    # The field comes back for each of the two frames that are due, and an
    # element of the series of times once, after the series grew by a copy on
    # the device.
    assert sum(line.startswith("FORT_SCOPED download ") for line in lines) == 3


@pytest.mark.cuda
def test_what_threads_of_reached_construct_call_runs_on_device(
    tmp_path,
    resident_builder,
):
    module, source = SUMS, SUMS_MAIN
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=2)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]

    # Both loops of every step run on the device.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 8
    )


def test_entry_has_same_names_wherever_it_is_prepared(tmp_path):
    names = []
    for place in ("one", "elsewhere/two"):
        directory = tmp_path / place
        directory.mkdir(parents=True)
        source = directory / "grid.f90"
        source.write_text(REACHED.read_text())
        prepared = prepare(
            ResidentProject(
                (source,), Selection(("grid::step", "grid::relax"))
            ),
            directory / "prepared",
            fortran=require_fortran(),
        )
        packages = json.loads(
            (directory / "prepared/packages.json").read_text()
        )
        names.append(
            sorted(
                item["entry"]["fortran_module"]
                for package in packages
                for item in package["entries"]
            )
        )
        assert len(names[-1]) == prepared["selection"]["entries"] == 2
    assert names[0] == names[1]


# A writer that reaches the buffer it writes out through a C address: no access
# can name that buffer.
ADDRESSED = RESIDENT / "stays/addressed/addressed.f90"


def test_buffer_that_host_code_reaches_through_address_stays_on_host(
    tmp_path,
):
    source = ADDRESSED
    reached = prepare(
        ResidentProject((source,), Selection((), reach=("advance",))),
        tmp_path / "reached",
        fortran=require_fortran(),
    )

    # Kept on the device, the buffer would bring every value back wherever
    # write_frame runs.
    # The fill stays on the host, and the call of the writer needs nothing.
    assert reached["selection"]["entries"] == 1
    assert [item["procedure"] for item in reached["selection"]["rejected"]] == [
        "addressed::fill"
    ]
    assert "frame%buffer" in reached["selection"]["rejected"][0]["reason"]
    assert [
        finding["access"]
        for finding in reached["audit"]
        if finding["access"] != "arrays"
    ] == []


ADDRESSED_MAIN = RESIDENT / "stays/addressed/main.f90"


@pytest.mark.cuda
def test_buffer_that_host_code_reaches_through_address_has_its_values_there(
    tmp_path,
    resident_builder,
):
    module, source = ADDRESSED, ADDRESSED_MAIN
    project = ResidentProject(
        (module, source), Selection((), reach=("advance",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert outputs[0].stdout == outputs[1].stdout

    # One stay throughout: nothing brings every value back.
    assert (
        max(
            int(value)
            for value in re.findall(r"\bgeneration=(\d+)", outputs[0].stderr)
        )
        == 1
    )
