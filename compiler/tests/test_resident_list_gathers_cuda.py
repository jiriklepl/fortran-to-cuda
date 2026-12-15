"""
A nest that reads the lists of the elements of an array, at run time: the
values are the native program's, also after the host changes a list.
"""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_cuda_toolchain
from compiler.tests.test_resident_list_gathers import INTERPOLATING, WALLS

pytestmark = pytest.mark.cuda


def test_interpolations_from_gathered_lists_are_the_native_ones(tmp_path):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "interpolating.f90"
    module.write_text(WALLS)
    program.write_text(INTERPOLATING)
    prepared = prepare(
        ResidentProject((module, program), Selection(("walls::interpolate",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="interpolating",
        programs={"interpolating": program},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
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
        return result.stdout, result.stderr.splitlines()

    values, trace = run("interpolating", FORT_RUNTIME_TRACE="1")
    assert values == run("interpolating-native")[0]
    assert len(values.splitlines()) == 3

    # The three calls run on the device, each from the lists as they are then.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace
        )
        == 3
    ), "\n".join(trace[-40:])
