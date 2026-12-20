"""
MOVE_ALLOC moves the allocation of an array component as it moves that of an
array: what is kept of it goes with it, and what the receiving component held
before is released first.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

FACES = RESIDENT / "moved_components/faces.f90"

MAIN = RESIDENT / "moved_components/main.f90"


def test_moving_allocation_of_component_releases_only_what_receiving_one_held(
    tmp_path,
):
    source = FACES
    result = prepare(
        ResidentProject((source,), Selection(("faces::smooth", "faces::step"))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    text = (tmp_path / "prepared/sources/faces.f90").read_text()
    assert result["followed"] == ["faces::swap"]
    swap = text[text.index("subroutine swap") :]

    # The allocations change their names; the values on the device stay with
    # them.
    # What a receiving component held before goes, and is released where the
    # statement stands.
    assert "host_modify" not in swap
    assert "observe" not in swap
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [
        ("CALL move_alloc(f % next, f % flux)", ["f%flux"]),
        ("CALL move_alloc(from = tmp, to = f % next)", ["f%next"]),
    ]
    assert swap.index("call resident%release(f%flux)") < swap.index(
        "call move_alloc(f % next, f % flux)"
    )
    assert (
        "resident" not in swap[: swap.index("call move_alloc(f % flux, tmp)")]
    )


@pytest.mark.cuda
def test_moved_components_keep_their_values_on_device(
    tmp_path, resident_builder
):
    module, source = FACES, MAIN
    project = ResidentProject(
        (module, source),
        Selection(("faces::smooth", "faces::step"), minimum_nests=1),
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

    # Every step runs on the device: the swap hands nothing back.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 5
    )
