"""Inputs and entry routines shared by distribution tests."""

import json
from pathlib import Path
from textwrap import dedent

from compiler.resident.project import PreparedProject
from compiler.tests.resident_application_support import prepare_sources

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


def prepare_walls(
    tmp_path: Path, opening: str, routines: tuple[str, ...]
) -> PreparedProject:
    """Prepare selected routines with this opening of the nest in fill."""
    prepared, _ = prepare_sources(
        tmp_path,
        {"walls.f90": WALLS.format(opening=opening)},
        routines,
        project_options={"follow": False},
    )
    return prepared


def list_entry_routines(tmp_path: Path) -> list[str]:
    """List the routine of each entry that the preparation made."""
    packages = json.loads((tmp_path / "prepared/packages.json").read_text())
    return [
        entry["entry_nests"]["procedure"]
        for package in packages
        for entry in package["entries"]
    ]
