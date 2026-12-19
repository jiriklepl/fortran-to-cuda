"""
Helpers that are handed arrays with lower bounds of their own, at run time: the
values are the native ones.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_helper_arrays_support import (
    GRADS,
    MAIN,
    POINTS,
    POINTS_MAIN,
)

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    ("routines", "program", "selected"),
    [
        (GRADS, MAIN, "grads::sums"),
        (POINTS, POINTS_MAIN, "grads::subgridstresses"),
    ],
)
def test_a_helper_reads_the_elements_of_the_array_it_is_handed(
    tmp_path, routines, program, selected, resident_builder
):
    module, source = tmp_path / "grads.f90", tmp_path / "graded.f90"
    module.write_text(routines)
    source.write_text(program)
    prepared = prepare(
        ResidentProject((module, source), Selection((selected,))),
        tmp_path / "prepared",
        fortran=resident_builder.get_fortran(),
    )
    assert not prepared["selection"]["rejected"]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="graded",
        programs={"graded": source},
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

    values, trace = run("graded", FORT_RUNTIME_TRACE="1")
    assert values == run("graded-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace
        )
        == 1
    )
