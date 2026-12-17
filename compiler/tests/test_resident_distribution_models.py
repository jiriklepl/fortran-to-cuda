"""
A Nest whose Distribution planning tries gives ISL a model it reads, whatever
its loop bounds and subscripts: a nest that cannot run in parallel is
rejected, and the other Selected routines still become Entries.
"""

import json
from pathlib import Path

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
# Distribution.
# It opens with `{nest}`.
WALLS = """module walls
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
{nest}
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
"""

# The statements that open the nest of `fill`.
NESTS = {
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

DEPENDENCE = (
    "Cannot parallelize: RAW possible loop-carried conflict involving lefts, "
    "v; conservative dependence model"
)


def prepare_walls(
    tmp_path: Path, nest: str, routines: tuple[str, ...]
) -> PreparedProject:
    """
    Prepare the Selected routines `routines` of `WALLS`, whose nest in `fill`
    opens with `nest`.
    """
    source = tmp_path / "walls.f90"
    source.write_text(WALLS.format(nest=nest))
    return prepare(
        ResidentProject((source,), Selection(routines), follow=False),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )


def list_entry_routines(tmp_path: Path) -> list[str]:
    """List the routine of each Entry that the preparation made."""
    packages = json.loads((tmp_path / "prepared/packages.json").read_text())
    return [
        entry["region"]["procedure"]
        for package in packages
        for entry in package["entries"]
    ]


@pytest.mark.parametrize("nest", NESTS.values(), ids=NESTS.keys())
def test_nest_rejected_for_dependence(tmp_path: Path, nest: str) -> None:
    prepared = prepare_walls(tmp_path, nest, ("walls::fill",))
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["procedure"] == "walls::fill"
    assert DEPENDENCE in rejected["reason"]
    assert prepared["selection"]["entries"] == 0


def test_other_selected_routine_becomes_entry(tmp_path: Path) -> None:
    prepared = prepare_walls(
        tmp_path, NESTS["real_bound"], ("walls::fill", "walls::other")
    )
    assert [
        rejected["procedure"] for rejected in prepared["selection"]["rejected"]
    ] == ["walls::fill"]
    assert list_entry_routines(tmp_path) == ["walls::other"]
