"""
A nest written in tiles without an OpenMP directive becomes one entry over its
points, while its tiles cover them.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

TILED = RESIDENT / "tiles/tiled.f90"

MAIN = RESIDENT / "tiles/run.f90"


def test_tiled_nest_without_directive_is_one_entry_that_runs_only_while_its_tiles_cover_points(
    tmp_path,
):
    source = TILED
    prepared = prepare(
        ResidentProject((source,), Selection(("tiled::differences",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    text = (tmp_path / "prepared/sources/tiled.f90").read_text()

    # A step that is not positive, or a last tile whose end is no INTEGER,
    # leaves the nest to its original statements rather than stopping a program
    # that is right.
    assert "fort_resident = int(tn,kind=c_int64_t) > 0_c_int64_t\n" in text
    assert "error stop" not in text


@pytest.mark.cuda
def test_tiled_nest_runs_on_device_and_its_original_statements_where_step_is_not_positive(
    tmp_path,
    resident_builder,
):
    module, source = TILED, MAIN
    project = ResidentProject(
        (module, source), Selection(("tiled::differences",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="run",
        programs={"run": source},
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

    output, trace = run("run", FORT_RUNTIME_TRACE="1")
    assert output == run("run-native")[0]

    # The first call runs on the device; the second, with no tile to run, runs
    # the original statements.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 1
    )
