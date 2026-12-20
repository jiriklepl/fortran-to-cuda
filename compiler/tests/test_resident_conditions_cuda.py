"""
An entry runs on the device where what it was compiled for holds when it is
called, and the host runs the rest.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

MODULE = RESIDENT / "conditions/levels.f90"

MAIN = RESIDENT / "conditions/march.f90"


def test_entry_runs_for_values_it_was_compiled_for_and_host_for_others(
    tmp_path,
    resident_builder,
):
    module, source = MODULE, MAIN
    project = ResidentProject(
        (module, source), Selection(("levels::*",), minimum_nests=2)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="march",
        programs={"march": source},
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

    output, trace = run("march", FORT_RUNTIME_TRACE="1")
    assert output == run("march-native")[0]
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )

    # Seven calls with two different levels run on the device; the one with
    # equal levels runs on the host.
    # So does the doubling of a strided section, which the entry could only take
    # for adjacent elements, and every value comes back for it; of an empty
    # section there is nothing to do.
    # The array is doubled on the device as a whole, then a part of it, then as
    # a whole again.
    assert launches == 7 + 3

    # The whole array was bound while the domain kept the part: the part came
    # back, which is said once.
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at levels::double::v"
        )
        == 1
    )
    assert "cannot be kept" not in trace
