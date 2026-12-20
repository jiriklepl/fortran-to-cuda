"""
A wall law in an application's own style compiles from its source: lists,
pointers, cases, vectors, privates.
"""

from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

LAW = RESIDENT / "wall_law/law.f90"


def test_flux_loop_of_wall_law_is_entry(tmp_path):
    source = LAW
    prepared = prepare(
        ResidentProject(
            (source,), Selection(("law::fluxes",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )

    # The pointer to the element is the element, the optional result has a
    # version without it.
    kinds = {
        next(
            key
            for key in ("pointer", "cases", "version", "returns", "loop")
            if key in item
        )
        for item in prepared["helpers"]
    }
    assert {"pointer", "cases", "version"} <= kinds
    text = Path(prepared["sources"][0]["resident"]).read_text()

    # The OpenMP directive is gone; what it said of the loop's scalars stays at
    # the DO statement.
    assert "!$omp" not in text
    assert (
        "do i = 1, size(points)  !$fort private(i, mag, p, tan_vect, vel, wall, xi)"
        in text
    )

    # The table of reciprocals goes to the entry element by element.
    call = text[text.index("call resident_require(fort_device_run(") :]
    assert all(f"drec({index})" in call for index in range(1, 7))

    # A LOGICAL scalar of the module goes in the entry's own kind.
    assert "logical(buoyant, c_bool)" in call


# The stress of a list of points without a wall law: the neighbour along the
# point's own component is chosen with a unit vector that the loop sets at the
# component, which only the point says.
def test_loop_that_sets_private_array_at_index_its_point_gives_is_entry(
    tmp_path,
):
    source = RESIDENT / "wall_law/viscous.f90"
    prepared = prepare(
        ResidentProject(
            (source,), Selection(("viscous::stress",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert [item for item in prepared["helpers"] if "cases" in item]
