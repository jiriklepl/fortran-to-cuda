"""
A routine whose USE statements rename an array of a module, beside one without
ONLY of that module, names its host's array by the name: the prepared program
builds and gives the native values.
"""

from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    run_program,
)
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
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"walls.f90": walls},
        {"interpolating": INTERPOLATING},
        ("walls::interpolate",),
    )
    return _Printed(
        run_program(binaries["interpolating"], cwd=tmp_path).output,
        run_program(binaries["interpolating-native"], cwd=tmp_path).output,
    )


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
