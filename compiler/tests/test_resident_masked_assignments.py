"""A WHERE statement in a selected procedure is a loop nest like an array assignment: the device runs it."""
import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain, required_fortran

MASKED = """module masked
implicit none
real(8), allocatable :: q(:,:,:)
integer, allocatable :: kind_of_cell(:,:,:)
real(8) :: reference = 0.25d0
contains
subroutine step()
integer :: i, j, k
do k = 1, size(q, 3)
  do j = 1, size(q, 2)
    do i = 1, size(q, 1)
      q(i, j, k) = 0.5d0 * q(i, j, k) + 1
    end do
  end do
end do
where (kind_of_cell(1:4, :, :) > 0) q(1:4, :, :) = reference
end subroutine
end module
"""

MAIN = """program main
use masked
implicit none
integer :: i, j, k, n
allocate(q(6, 5, 4), kind_of_cell(6, 5, 4))
do k = 1, 4
  do j = 1, 5
    do i = 1, 6
      q(i, j, k) = sin(0.1d0 * (i + 7 * j + 31 * k))
      kind_of_cell(i, j, k) = mod(i + j + k, 3)
    end do
  end do
end do
!$fort enter
do n = 1, 3
  call step()
end do
!$fort leave
print '(es25.17)', sum(q)
!$fort close
end program
"""


def test_a_where_statement_of_a_selected_procedure_is_a_nest(tmp_path):
    source = tmp_path / "masked.f90"
    source.write_text(MASKED)
    result = prepare(ResidentProject((source,), Selection(("masked::step",))), tmp_path / "prepared",
                     fortran=required_fortran())
    # Both nests are entries, and no host statement takes an array.
    assert (result["selection"]["entries"], result["audit"]) == (1, [])
    assert result["selection"]["nests"] == 2


@pytest.mark.cuda
def test_a_where_statement_runs_on_the_device(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "masked.f90", tmp_path / "main.f90"
    module.write_text(MASKED)
    source.write_text(MAIN)
    project = ResidentProject((module, source), Selection(("masked::step",), minimum_nests=2))
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(prepared, tmp_path / "built", name="main", programs={"main": source}, fortran=fortran,
                     cxx=host, nvcc=nvcc, architecture=architecture, jobs=min(8, os.cpu_count() or 2))

    def run(name, **variables):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("FORT_")}
        environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables)
        result = subprocess.run([str(binaries[name])], cwd=tmp_path, env=environment,
                                capture_output=True, text=True, timeout=300, check=False)
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    # q comes back once, for the print after the stay.
    assert sum(line.startswith("FORT_SCOPED download ") for line in trace.splitlines()) == 1
