"""
A nest that reads the lists of the elements of an array, at run time: the
values are the native program's, also after the host changes a list.
"""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_cuda_toolchain
from compiler.tests.test_resident_list_gathers import WALLS

pytestmark = pytest.mark.cuda

# Lists of several lengths, one of which starts at zero, with an element the
# nest does not read; then the host changes a coefficient and gives a point a
# longer list.
MAIN = """program interpolating
use walls
implicit none
integer :: i, j, first
allocate(points(6), u(12), w(6))
u = [(0.5d0 * i, i = 1, 12)]
do i = 1, 6
  first = merge(0, 1, i == 4)
  points(i)%n = mod(i, 3) + 1
  allocate(points(i)%ip(first:points(i)%n))
  do j = first, points(i)%n
    points(i)%ip(j) = stencil_point(1 + mod(i + 2 * j, 12), 0.25d0 * (i + j))
  end do
end do
!$fort enter
call interpolate()
!$fort leave
print '(6f10.4)', w
points(2)%ip(1)%coef = 4
deallocate(points(5)%ip)
allocate(points(5)%ip(4))
points(5)%n = 4
points(5)%ip = [(stencil_point(j + 6, 0.125d0 * j), j = 1, 4)]
!$fort enter
call interpolate()
!$fort leave
print '(6f10.4)', w
!$fort close
end program
"""


def test_interpolations_from_gathered_lists_are_the_native_ones(tmp_path):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "interpolating.f90"
    module.write_text(WALLS)
    program.write_text(MAIN)
    prepared = prepare(
        ResidentProject((module, program), Selection(("walls::interpolate",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="interpolating",
        programs={"interpolating": program},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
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
        return result.stdout, result.stderr.splitlines()

    values, trace = run("interpolating", FORT_RUNTIME_TRACE="1")
    assert values == run("interpolating-native")[0]
    assert len(values.splitlines()) == 2

    # Both calls run on the device, each from the lists as they are then.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace
        )
        == 2
    ), "\n".join(trace[-40:])
