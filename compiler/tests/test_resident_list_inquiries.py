"""
A nest over a list may ask for the list's extent and bounds: SIZE, LBOUND and
UBOUND along its one axis.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

SCATTER_SOURCE = RESIDENT / "list_inquiries/scatter.f90"
SCATTER = SCATTER_SOURCE.read_text()

MAIN = RESIDENT / "list_inquiries/main.f90"


@pytest.mark.parametrize(
    "bounds", ["1, size(up)", "1, size(up, 1)", "lbound(up, 1), ubound(up, 1)"]
)
def test_nest_over_list_that_asks_for_its_bounds_is_entry(tmp_path, bounds):
    source = tmp_path / "scatter.f90"
    source.write_text(SCATTER.replace("lbound(up, 1), ubound(up, 1)", bounds))
    result = prepare(
        ResidentProject((source,), Selection(("work::scatter",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_bounds_of_list_that_starts_at_zero_reach_device(
    tmp_path, resident_builder
):
    module, source = SCATTER_SOURCE, MAIN
    project = ResidentProject(
        (module, source), Selection(("work::scatter",), minimum_nests=1)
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
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in outputs[0].stderr.splitlines()
        )
        == 1
    )
