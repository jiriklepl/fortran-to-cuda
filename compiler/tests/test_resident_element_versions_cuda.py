"""
A nest that hands elements of an array of derived type to a routine, at run
time: the values are the native program's.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_element_versions import (
    SHAPES_SOURCE,
    USER_SOURCE,
)

pytestmark = pytest.mark.cuda

# Points that read a field in an order of their own, and the samples they take.
MAIN = RESIDENT / "element_versions/sampling.f90"


def test_samples_that_routine_takes_of_each_element_are_native_ones(
    tmp_path,
    resident_builder,
):
    sources = (SHAPES_SOURCE, USER_SOURCE, MAIN)
    prepared = prepare(
        ResidentProject(sources, Selection(("user::sample",))),
        tmp_path / "prepared",
        fortran=resident_builder.get_fortran(),
    )
    assert not prepared["selection"]["rejected"]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="sampling",
        programs={"sampling": MAIN},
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

    values, trace = run("sampling", FORT_RUNTIME_TRACE="1")
    assert values == run("sampling-native")[0]
    assert len(values.split()) == 7

    # The nest runs on the device.
    assert any(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace
    )
