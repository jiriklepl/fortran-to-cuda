"""
A nest that reads an array through index values where it writes it through
others, at run time: the values are the native program's, on the device where
no read meets the write of another iteration and on the host where one does.
"""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_cuda_toolchain
from compiler.tests.test_resident_index_reads import FILL

pytestmark = pytest.mark.cuda

# Each point writes an even cell from its odd neighbours; then one point reads
# the cell that another writes.
MAIN = """program filling
use walls
implicit none
integer :: i
allocate(points(8), v(20))
v = [(0.5d0 * i, i = 1, 20)]
do i = 1, 8
  points(i) = point(2 * i, 2 * i - 1, 2 * i + 1)
end do
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
points(3)%left = points(2)%xi
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
!$fort close
end program
"""


def test_reads_beside_index_writes_are_the_native_ones(tmp_path):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "filling.f90"
    module.write_text(FILL)
    program.write_text(MAIN)
    prepared = prepare(
        ResidentProject((module, program), Selection(("walls::fill",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="filling",
        programs={"filling": program},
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

    values, trace = run("filling", FORT_RUNTIME_TRACE="1")
    assert values == run("filling-native")[0]
    assert len(values.splitlines()) == 2

    # The first call runs on the device; the second, whose point 3 reads the
    # cell that point 2 writes, on the host.
    launches = [
        line
        for line in trace
        if line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
    ]
    assert len(launches) == 1, "\n".join(trace[-40:])
