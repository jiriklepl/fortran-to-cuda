"""
The wall law compiled from its own source runs on the device and gives the
host's bits.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_wall_law import LAW

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "wall_law/run_law.f90"


def test_wall_law_runs_on_device_with_host_bits(tmp_path, resident_builder):
    module, source = LAW, MAIN
    project = ResidentProject(
        (module, source), Selection(("law::fluxes",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="law",
        programs={"law": source},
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

    output, trace = run("law", FORT_RUNTIME_TRACE="1")
    assert output == run("law-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 2
    )
