"""
A nest that reads an array through index values where it writes it through
others, at run time: the values are the native program's, on the device where
no read meets the write of another iteration and on the host where one does.
"""

import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import require_cuda_toolchain
from compiler.tests.test_resident_index_reads import (
    CHANGES,
    CHANGING,
    FILL,
    GUARDED,
    PASSES,
    READ_PASS,
    WRITE_PASS,
)

pytestmark = pytest.mark.cuda

# Each point writes an even cell from itself and the odd cell on its right.
# Then one point reads the cell that another writes.
MAIN = """program filling
use walls
implicit none
integer :: i
allocate(points(8), v(20))
v = [(0.5d0 * i, i = 1, 20)]
do i = 1, 8
  points(i) = point(2 * i, 2 * i, 2 * i + 1)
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


# The first nest writes each cell, the second reads the next one: joined, the
# read of one iteration would race the write of another.
PASSING = """program passing
use passes
implicit none
integer :: i, n
n = 4000000
allocate(cell(n), a(n + 1), b(n), v(n))
do i = 1, n
  cell(i) = i
  v(i) = i
end do
a = 0
b = 0
!$fort enter
call twopass()
!$fort leave
print '(a, f24.1)', 'sum of b: ', sum(b)
!$fort close
end program
"""


# Odd points have no neighbour on the left, 0; no left names the cell of
# another point.
GUARDING = """program guarding
use walls
implicit none
integer :: i
allocate(points(8), v(20))
v = [(0.5d0 * i, i = 1, 20)]
do i = 1, 8
  if (mod(i, 2) == 1) then
    points(i) = point(2 * i, 0)
  else
    points(i) = point(2 * i, 2 * i - 1)
  end if
end do
!$fort enter
call fill()
!$fort leave
print '(20f8.3)', v
!$fort close
end program
"""


# Point i writes cell 2i + 2.
# When the call checks, every point reads cell 1, which no point writes; the
# nest moves the read to cell 4, which point 1 writes.
SHIFTING = """program shifting
use walls
implicit none
integer :: i, n
n = 1000000
allocate(points(n), v(2 * n + 8), w(n))
do i = 1, n
  points(i) = point(2 * i + 2, 1, 0)
end do
v = [(dble(i), i = 1, 2 * n + 8)]
w = 0
!$fort enter
call fill()
!$fort leave
print '(a, f24.1)', 'sum of v: ', sum(v)
print '(a, f24.1)', 'sum of w: ', sum(w)
!$fort close
end program
"""


class Run(NamedTuple):
    """What a program printed, and the trace of its runtime."""

    output: str
    trace: list[str]


def build_program(tmp_path, module_text, program_text, procedure):
    """
    Build the program, with the module's procedure as an entry, and its native
    twin.

    Returns the paths of the binaries by name: the program's own name, and that
    name with ``-native``.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "module.f90", tmp_path / "program.f90"
    module.write_text(module_text)
    program.write_text(program_text)
    prepared = prepare(
        ResidentProject((module, program), Selection((procedure,))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    return build(
        prepared,
        tmp_path / "built",
        name="program",
        programs={"program": program},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )


def run_program(binary: Path, **variables) -> Run:
    """Run a binary in its own directory, with the variables set."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables)
    result = subprocess.run(
        [str(binary)],
        cwd=binary.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return Run(result.stdout, result.stderr.splitlines())


def list_launches(trace: list[str]) -> list[str]:
    """List the lines of a trace that launch a kernel."""
    return [
        line
        for line in trace
        if line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
    ]


def test_reads_beside_index_writes_are_the_native_ones(tmp_path):
    binaries = build_program(tmp_path, FILL, MAIN, "walls::fill")
    device = run_program(binaries["program"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["program-native"])
    assert device.output == native.output
    assert len(device.output.splitlines()) == 2

    # The first call, whose points read the cells they write, runs on the device.
    # The second, whose point 3 reads the cell that point 2 writes, on the host.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


def test_a_nest_that_only_reads_the_array_runs_after_the_one_that_writes_it(
    tmp_path,
):
    binaries = build_program(
        tmp_path,
        PASSES.format(nests=WRITE_PASS + READ_PASS),
        PASSING,
        "passes::twopass",
    )
    device = run_program(binaries["program"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["program-native"])
    assert device.output == native.output

    # Each nest runs on the device, in a launch of its own.
    launches = list_launches(device.trace)
    assert len(launches) == 2, "\n".join(device.trace[-40:])


def test_a_read_that_its_iteration_skips_keeps_the_nest_on_the_device(
    tmp_path,
):
    binaries = build_program(tmp_path, GUARDED, GUARDING, "walls::fill")
    device = run_program(binaries["program"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["program-native"])
    assert device.output == native.output

    # A point whose left is 0 does not check it: the nest runs on the device.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


@pytest.mark.parametrize("body", CHANGES.values(), ids=CHANGES.keys())
def test_a_nest_that_changes_what_its_check_reads_keeps_the_native_values(
    tmp_path, body
):
    binaries = build_program(
        tmp_path, CHANGING.format(body=body), SHIFTING, "walls::fill"
    )
    device = run_program(binaries["program"], FORT_RUNTIME_TRACE="1")
    native = run_program(binaries["program-native"])
    assert device.output == native.output

    # A check before the nest would pass, and the reads of cell 4 race the
    # write of point 1: the nest runs on the host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])
