"""
A routine whose USE statements rename an array of a module, beside one without
ONLY of that module, names its host's array by the name: the prepared program
builds and gives the native values.
"""

import os
import subprocess
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import LANGUAGE

pytestmark = pytest.mark.cuda

# Two modules with an array of one name: that of ``walls`` holds pointer
# lists, that of ``tables`` allocatable ones.
WALLS = (LANGUAGE / "resolver/walls.f90").read_text()

# The lists of ``tables`` hold coefficients that the sums would show.
INTERPOLATING = LANGUAGE / "resolver/interpolating.f90"


class _Printed(NamedTuple):
    """What the prepared build of the program printed, and the native one."""

    values: str
    native_values: str


def _run(tmp_path, resident_builder, walls):
    """
    Prepare, build and run the program with the module ``walls``, beside its
    native build.
    """
    module, program = tmp_path / "walls.f90", INTERPOLATING
    module.write_text(walls)
    prepared = prepare(
        ResidentProject((module, program), Selection(("walls::interpolate",))),
        tmp_path / "prepared",
        fortran=resident_builder.get_fortran(),
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="interpolating",
        programs={"interpolating": program},
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    values = []
    for name in ("interpolating", "interpolating-native"):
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
        values.append(result.stdout)
    return _Printed(*values)


@pytest.mark.parametrize(
    "renaming",
    ["use tables, only: far => points", "use tables, far => points"],
    ids=["only", "plain"],
)
def test_renamed_array_leaves_host_array_to_its_name(
    tmp_path, renaming, resident_builder
):
    walls = WALLS.replace("use tables, only: far => points", renaming)
    printed = _run(tmp_path, resident_builder, walls)
    assert printed.values == printed.native_values
    assert printed.values.split() == ["1.2500", "5.0000", "12.5000"]
