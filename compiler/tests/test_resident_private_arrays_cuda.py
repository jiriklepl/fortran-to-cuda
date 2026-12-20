"""
A filter with a private line buffer at run time: the device's fields are those
of the native build.
"""

import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_private_arrays import EXCHANGE, FILTER

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "private_arrays/filtering.f90"


class Filter(NamedTuple):
    """A module that filters a field, and what its preparation and run show."""

    module_text: Path

    # The name of the module, which names its file and which the main program
    # uses.
    name: str

    selection: Selection

    # The buffers that the domain lends to the entries of `smooth`.
    buffers: list[str]

    # The launches that one call of `smooth` makes.
    launches: int


@pytest.mark.parametrize(
    ("module_text", "name", "selection", "buffers", "launches"),
    [
        Filter(
            FILTER,
            "filters",
            Selection(("filters::smooth",), minimum_nests=4),
            ["tmp"],
            2,
        ),
        Filter(
            EXCHANGE,
            "exchange",
            Selection(
                ("exchange::smooth",),
                minimum_nests=10,
                inline=("*::smooth::line",),
            ),
            ["act", "tmp"],
            3,
        ),
    ],
)
def test_filtered_field_is_native_one(
    tmp_path, module_text, name, selection, buffers, launches, resident_builder
):
    source = MAIN
    if name != "filters":
        source = tmp_path / MAIN.name
        source.write_text(
            MAIN.read_text().replace("use filters", f"use {name}")
        )
    project = ResidentProject((module_text, source), selection)
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    assert prepared["temporaries"] == [
        {"procedure": f"{name}::smooth", "name": buffer} for buffer in buffers
    ]
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="filtering",
        programs={"filtering": source},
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

    values, trace = run("filtering", FORT_RUNTIME_TRACE="1")
    assert values == run("filtering-native")[0]

    # The buffers are made once for the lines of each direction, and nothing
    # waits to give them back.
    made = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    assert made == 3 * 2 * launches
    assert (
        sum(
            line.startswith("FORT_SCOPED retire ")
            for line in trace.splitlines()
        )
        == 0
    )
