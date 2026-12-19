"""
A nest that planning tries to distribute gives ISL a model it can read, also
where a loop bound or a subscript is not affine: a nest that cannot run in
parallel is rejected, and the other selected routines still become entries.
"""

import json
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.project import (
    PreparedProject,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

# The nest of `fill` writes `v(i)` and reads `v(lefts(i))`, which may be an
# element that another iteration writes: the proof fails, and planning tries a
# distribution.
# The nest's body opens with `{opening}`.
WALLS = dedent("""\
    module walls
    implicit none
    integer, allocatable :: lefts(:)
    real(8), allocatable :: u(:), v(:), w(:)
    real(8) :: reach
    integer :: steps
    contains
    subroutine fill(n, m)
      integer, intent(in) :: n, m
      integer :: i, j
      do i = 1, size(lefts)
    {opening}
        v(i) = v(lefts(i)) + 1.0d0
      end do
    end subroutine
    subroutine other()
      integer :: i
      do i = 1, size(w)
        w(i) = 2.0d0 * w(i)
      end do
    end subroutine
    end module
    """)

# The statements that open the body of `fill`'s nest.
OPENINGS = {
    # An inner loop bounded by a function of a REAL.
    "real_bound": """\
    do j = 1, nint(reach)
      w(i) = w(i) + 1.0d0
    end do""",
    # The same loop bounded by an INTEGER.
    "integer_bound": """\
    do j = 1, steps
      w(i) = w(i) + 1.0d0
    end do""",
    # A subscript that is no affine expression of the dummy arguments.
    "unknown_subscript": "    w(i) = w(i) + u(n * m)",
}

# Why the nest of `fill` is rejected.
DEPENDENCE_REASON = (
    "Cannot parallelize: RAW possible loop-carried conflict involving lefts, "
    "v; conservative dependence model"
)


def prepare_walls(
    tmp_path: Path, opening: str, routines: tuple[str, ...]
) -> PreparedProject:
    """
    Prepare the selected routines `routines` of `WALLS`, whose nest in `fill`
    opens its body with `opening`.
    """
    source = tmp_path / "walls.f90"
    source.write_text(WALLS.format(opening=opening))
    return prepare(
        ResidentProject((source,), Selection(routines), follow=False),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )


def list_entry_routines(tmp_path: Path) -> list[str]:
    """List the routine of each entry that the preparation made."""
    packages = json.loads((tmp_path / "prepared/packages.json").read_text())
    return [
        entry["entry_nests"]["procedure"]
        for package in packages
        for entry in package["entries"]
    ]


@pytest.mark.parametrize("opening", OPENINGS.values(), ids=OPENINGS.keys())
def test_nest_rejected_for_dependence(tmp_path: Path, opening: str) -> None:
    prepared = prepare_walls(tmp_path, opening, ("walls::fill",))
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["procedure"] == "walls::fill"
    assert DEPENDENCE_REASON in rejected["reason"]
    assert prepared["selection"]["entries"] == 0


def test_other_selected_routine_becomes_entry(tmp_path: Path) -> None:
    prepared = prepare_walls(
        tmp_path, OPENINGS["real_bound"], ("walls::fill", "walls::other")
    )
    assert [
        rejected["procedure"] for rejected in prepared["selection"]["rejected"]
    ] == ["walls::fill"]
    assert list_entry_routines(tmp_path) == ["walls::other"]
