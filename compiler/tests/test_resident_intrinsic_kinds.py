"""
A kind that an intrinsic module gives a nest (``real32`` of ``iso_fortran_env``)
reaches its entry as a value.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

FILLS = RESIDENT / "intrinsic_kinds/fills.f90"

MAIN = RESIDENT / "intrinsic_kinds/main.f90"


def test_nest_that_converts_to_kind_of_intrinsic_module_is_entry(
    tmp_path,
):
    source = FILLS
    result = prepare(
        ResidentProject((source,), Selection(("fills::fill",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_conversion_to_kind_of_intrinsic_module_runs_on_device(
    tmp_path,
    resident_builder,
):
    module, source = FILLS, MAIN
    project = ResidentProject(
        (module, source), Selection(("fills::fill",), minimum_nests=1)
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
        == 1
    )
