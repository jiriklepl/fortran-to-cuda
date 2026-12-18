"""
A routine whose USE statements rename an array of a module, beside one without
ONLY of that module, names its host's array by the name: the prepared program
builds and gives the native values.
"""

import os
import subprocess
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)

pytestmark = pytest.mark.cuda

# Two modules with an array of one name: that of ``walls`` holds pointer
# lists, that of ``tables`` allocatable ones.
WALLS = dedent("""\
    module tables
    implicit none
    type stencil_point
      integer :: xi
      real(8) :: coef
    end type
    type point
      integer :: n
      type(stencil_point), allocatable :: ip(:)
    end type
    type(point), allocatable :: points(:)
    end module

    module walls
    use tables, only: stencil_point
    implicit none
    type held
      integer :: n
      type(stencil_point), pointer :: ip(:)
    end type
    type(held), allocatable :: points(:)
    real(8), allocatable :: u(:), w(:)
    contains
    subroutine interpolate()
      use tables, only: far => points
      use tables
      integer :: i, j
      real(8) :: s
      do i = 1, size(points)
        s = 0
        do j = 1, points(i)%n
          s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
        end do
        w(i) = s
      end do
    end subroutine
    end module
    """)

# The lists of ``tables`` hold coefficients that the sums would show.
INTERPOLATING = dedent("""\
    program interpolating
    use tables, only: other => points
    use walls
    implicit none
    integer :: i, j
    allocate(u(6), w(3), points(3))
    allocate(other(3))
    u = [(1d0 * i, i = 1, 6)]
    do i = 1, 3
      points(i)%n = i + 1
      allocate(points(i)%ip(i + 1))
      do j = 1, i + 1
        points(i)%ip(j)%xi = j + i - 1
        points(i)%ip(j)%coef = 0.25d0 * j
      end do
      allocate(other(i)%ip(1))
      other(i)%n = 1
      other(i)%ip(1) = stencil_point(5, 100d0)
    end do
    call interpolate()
    print '(3f10.4)', w
    end program
    """)


class _Printed(NamedTuple):
    """What the prepared build of the program printed, and the native one."""

    values: str
    native_values: str


def _run(tmp_path, build_cache, walls):
    """
    Prepare, build and run the program with the module ``walls``, beside its
    native build.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "interpolating.f90"
    module.write_text(walls)
    program.write_text(INTERPOLATING)
    prepared = prepare(
        ResidentProject((module, program), Selection(("walls::interpolate",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    binaries = build(
        prepared,
        tmp_path / "built",
        name="interpolating",
        programs={"interpolating": program},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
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
    tmp_path, renaming, build_cache
):
    walls = WALLS.replace("use tables, only: far => points", renaming)
    printed = _run(tmp_path, build_cache, walls)
    assert printed.values == printed.native_values
    assert printed.values.split() == ["1.2500", "5.0000", "12.5000"]
