"""
An ALLOCATE that takes its type and shape from an array the device keeps reads
none of its values.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

MOLDS = RESIDENT / "allocations/molds.f90"

MAIN = RESIDENT / "allocations/main.f90"


def test_allocation_after_shape_of_kept_array_reads_none_of_it(
    tmp_path,
):
    source = MOLDS
    result = prepare(
        ResidentProject((source,), Selection(("molds::step",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )

    # MOLD takes the type and the shape of a; SOURCE takes its values as well.
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [("ALLOCATE(c, SOURCE = a)", ["a"])]


@pytest.mark.cuda
def test_allocation_after_shape_of_kept_array_leaves_it_on_device(
    tmp_path,
    resident_builder,
):
    module, source = MOLDS, MAIN
    project = ResidentProject(
        (module, source), Selection(("molds::step",), minimum_nests=2)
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

    # a comes back for SOURCE, and b, which the device computes, for the print.
    # c the host made itself, and the device only reads it.
    assert (
        sum(
            line.startswith("FORT_SCOPED download ")
            for line in trace.splitlines()
        )
        == 2
    )
