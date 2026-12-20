"""
A WHERE statement in a selected routine is a nest like an array
assignment, and a nest may set the scalars of the BLOCK construct it stands in:
the device runs both.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

MASKED = RESIDENT / "masked_assignments/masked/masked.f90"

MAIN = RESIDENT / "masked_assignments/masked/main.f90"


def test_where_statement_in_selected_routine_is_nest(tmp_path):
    source = MASKED
    result = prepare(
        ResidentProject((source,), Selection(("masked::step",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )

    # Both nests are entries, and no host statement takes an array.
    assert (result["selection"]["entries"], result["audit"]) == (1, [])
    assert result["selection"]["nests"] == 2


@pytest.mark.cuda
def test_where_statement_runs_on_device(tmp_path, resident_builder):
    module, source = MASKED, MAIN
    project = ResidentProject(
        (module, source), Selection(("masked::step",), minimum_nests=2)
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

    # q comes back once, for the print after the stay.
    assert (
        sum(
            line.startswith("FORT_SCOPED download ")
            for line in trace.splitlines()
        )
        == 1
    )


BLOCKS = RESIDENT / "masked_assignments/blocks/blocks.f90"


def test_nest_that_sets_scalars_of_block_around_it_is_entry(
    tmp_path,
):
    source = BLOCKS
    result = prepare(
        ResidentProject((source,), Selection(("blocks::smooth",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )

    # The block's own scalars are private to the nest, as the routine's own
    # would be.
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


BLOCKS_MAIN = RESIDENT / "masked_assignments/blocks/main.f90"


@pytest.mark.cuda
def test_nest_that_sets_scalars_of_block_around_it_runs_on_device(
    tmp_path,
    resident_builder,
):
    module, source = BLOCKS, BLOCKS_MAIN
    project = ResidentProject(
        (module, source), Selection(("blocks::smooth",), minimum_nests=1)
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
