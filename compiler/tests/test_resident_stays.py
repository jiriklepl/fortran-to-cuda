"""Host code that runs while a stay is open is looked at, wherever the stay was opened: in the source or by an edit,
in the procedure that runs it or in one that it calls."""
import json
import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.directives import stay_holders
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain, required_fortran

WORK = """module work
implicit none
contains
subroutine scale(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 2 * x(i) + 1
end do
end subroutine
! The stay it opens goes on in its caller.
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
!$fort enter
call scale(x, n)
end subroutine
end module
"""

MAIN = """program main
use work
implicit none
real(8), allocatable :: x(:)
integer :: k
allocate(x(100))
x = 1
do k = 1, 3
  call step(x, 100)
  ! Host code of the caller, in the stay: the device has the newest values of x.
  x(1:50) = x(1:50) + 1
end do
!$fort leave
print '(es25.17)', sum(x)
!$fort close
end program
"""


def test_the_procedures_that_open_a_stay_are_found_by_their_directives():
    stays = stay_holders([WORK, MAIN.replace("allocate(x(100))\n", "allocate(x(100))\n!$fort stay\n")])
    assert stays.entering == {"work::step"}
    assert stays.staying == {"$program::main"}


def _audited(tmp_path, work, main, **options):
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(work)
    source.write_text(main)
    prepared = prepare(ResidentProject((module, source), Selection(("work::scale",)), **options),
                       tmp_path / "prepared", fortran=required_fortran())
    return {item["text"].strip(): (item["procedure"], item["access"], item["arrays"]) for item in prepared["audit"]}


def test_host_code_of_a_caller_runs_in_the_stay_its_callee_opened(tmp_path):
    audit = _audited(tmp_path, WORK, MAIN)
    # The caller hands x to a call in which entries run: x may be on the device when its statement runs.
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == ("$program::main", "arrays", ["x"])


def test_host_code_runs_in_a_stay_that_an_edit_opens(tmp_path):
    def edit(texts):
        return {path: text.replace("call scale(x, n)", "!$fort enter\ncall scale(x, n)")
                for path, text in texts.items() if "call scale(x, n)" in text}

    audit = _audited(tmp_path, WORK.replace("!$fort enter\n", ""), MAIN, edit=edit)
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == ("$program::main", "arrays", ["x"])


def test_host_code_outside_every_stay_is_not_looked_at(tmp_path):
    work = WORK.replace("!$fort enter\n", "")
    audit = _audited(tmp_path, work, MAIN.replace("!$fort leave\n", "").replace("!$fort close\n", ""))
    assert audit == {}


@pytest.mark.cuda
def test_host_code_in_a_stay_opened_by_a_callee_sees_and_leaves_the_newest_values(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(WORK)
    source.write_text(MAIN)
    project = ResidentProject((module, source), Selection(("work::scale",), minimum_nests=1))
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
    assert sum(line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")) for line in trace.splitlines()) == 3


REACHED = """module grid
implicit none
contains
subroutine smooth(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 2, n
  x(i) = x(i) + 0.5d0 * x(i - 1)
end do
end subroutine
subroutine relax(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = 0.25d0 * x(i)
end do
call smooth(x, n)
end subroutine
subroutine step(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: i
do i = 1, n
  x(i) = x(i) + 1
end do
call relax(x, n)
end subroutine
! Its loop holds entries only once what it calls is selected.
subroutine stages(x, n)
integer, intent(in) :: n
real(8), intent(inout) :: x(n)
integer :: k
do k = 1, 3
  call relax(x, n)
end do
end subroutine
end module
"""


def test_a_selection_reaches_from_a_procedure_to_all_it_calls(tmp_path):
    source = tmp_path / "grid.f90"
    source.write_text(REACHED)
    named = prepare(ResidentProject((source,), Selection(("grid::step",))), tmp_path / "named",
                    fortran=required_fortran())
    reached = prepare(ResidentProject((source,), Selection((), reach=("step",))), tmp_path / "reached",
                      fortran=required_fortran())
    # Named alone, step compiles its own nest; relax and smooth are followed, and their nests stay on the host.
    assert (named["selection"]["entries"], named["followed"]) == (1, ["grid::relax", "grid::smooth"])
    # Reached from step, relax and what it calls are selected: smooth's carried loop is rejected where it stands.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert [item["procedure"] for item in reached["selection"]["rejected"]] == ["grid::smooth"]
    # A loop of the root calls relax: relax launches entries once selected, so the loop holds them, and relax
    # and smooth are selected.
    staged = prepare(ResidentProject((source,), Selection((), reach=("stages",))), tmp_path / "staged",
                     fortran=required_fortran())
    assert (staged["selection"]["entries"], staged["followed"]) == (1, [])
    # The loop of the root runs around relax's entries on the host.
    assert sorted(item["procedure"] for item in staged["selection"]["rejected"]) == ["grid::smooth", "grid::stages"]


def test_an_entry_has_the_same_names_wherever_it_is_prepared(tmp_path):
    names = []
    for place in ("one", "elsewhere/two"):
        directory = tmp_path / place
        directory.mkdir(parents=True)
        source = directory / "grid.f90"
        source.write_text(REACHED)
        prepared = prepare(ResidentProject((source,), Selection(("grid::step", "grid::relax"))), directory / "prepared",
                           fortran=required_fortran())
        packages = json.loads((directory / "prepared/packages.json").read_text())
        names.append(sorted(item["entry"]["fortran_module"] for package in packages for item in package["entries"]))
        assert len(names[-1]) == prepared["selection"]["entries"] == 2
    assert names[0] == names[1]
