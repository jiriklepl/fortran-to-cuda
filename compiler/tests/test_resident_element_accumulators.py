"""A nest that accumulates into one element of an array, which none of its loops chooses, accumulates in a scalar."""
import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_element_accumulators, lower_reductions
from compiler.tests.resident_application_support import cuda_toolchain, fortran_compiler, required_fortran

# The flow through two faces of a box, each summed into its element of a small array.
FACES = """module faces
implicit none
integer, parameter :: we = 1, ea = 2
real(8), allocatable :: u(:,:,:)
integer, allocatable :: kinds(:,:,:)
contains
subroutine through(flows)
real(8), intent(out) :: flows(2)
real(8) :: flux(6)
integer :: j, k, nx
flux = 0
nx = size(u, 1) - 1
if (nx > 1) then
  do k = 1, size(u, 3)
    do j = 1, size(u, 2)
      if (kinds(0,j,k) <= 0) flux(We) = flux(We) + u(0,j,k)
    end do
  end do
end if
!$fort reduction(+: flux)
do k = 1, size(u, 3)
  do j = 1, size(u, 2)
    flux(ea) = flux(ea) - u(nx,j,k)
  end do
end do
flows = flux(1:2)
end subroutine
end module
"""


def test_the_element_becomes_a_scalar_that_the_nest_accumulates_in():
    text, records = lower_element_accumulators(FACES, ["faces::through"])
    assert records == [{"procedure": "faces::through", "line": 14, "elements": ["flux(We)"]},
                       {"procedure": "faces::through", "line": 21, "elements": ["flux(ea)"]}]
    assert "REAL(KIND = 8) :: fort_elt1\n" in text
    assert ("  fort_elt1 = flux(We)\n  do k = 1, size(u, 3)\n    do j = 1, size(u, 2)\n"
            "      if (kinds(0,j,k) <= 0) fort_elt1 = fort_elt1 + u(0,j,k)\n    end do\n  end do\n"
            "  flux(We) = fort_elt1\nend if\n") in text
    # The directive stands right before its nest, and says of the scalar what it says of the array.
    assert ("fort_elt2 = flux(ea)\n!$fort reduction(+: flux) reduction(+: fort_elt2)\ndo k = 1, size(u, 3)\n"
            "  do j = 1, size(u, 2)\n    fort_elt2 = fort_elt2 - u(nx,j,k)\n") in text
    assert "end do\nflux(ea) = fort_elt2\nflows = flux(1:2)\n" in text
    # The nests then only accumulate scalars: the one the directive names is rewritten, the other where the
    # description leaves the order of sums free.
    assert [record.get("variables") for record in lower_reductions(text, ["faces::through"])[1]] == [
        None, ["fort_elt2"]]
    assert [record.get("variables") for record in lower_reductions(text, ["faces::through"], unordered=["*"])[1]] \
        == [["fort_elt1"], ["fort_elt2"]]


@pytest.mark.parametrize(("old", "new"), [
    # A loop chooses the element.
    ("flux(We) = flux(We) + u(0,j,k)", "flux(k) = flux(k) + u(0,j,k)"),
    # The nest reads another element, or the array whole.
    ("flux(We) = flux(We) + u(0,j,k)", "flux(We) = flux(We) + u(0,j,k) * flux(ea)"),
    ("flux(We) = flux(We) + u(0,j,k)", "flux(We) = flux(We) + u(0,j,k) * sum(flux)"),
    # It writes two elements.
    ("flux(We) = flux(We) + u(0,j,k)", "flux(We) = flux(We) + u(0,j,k)\n      flux(ea) = 0"),
    # It writes an array element of another kind.
    ("flux(We) = flux(We) + u(0,j,k)", "flux(We) = flux(We) + u(0,j,k)\n      u(0,j,k) = 0"),
    # The array may have other names.
    ("real(8) :: flux(6)", "real(8), target :: flux(6)"),
])
def test_a_nest_that_does_more_with_the_array_stays_as_it_is(old, new):
    first = FACES.split("!$fort")[0] + "flows = flux(1:2)\nend subroutine\nend module\n"
    assert first.count(old) == 1
    changed = first.replace(old, new)
    assert lower_element_accumulators(changed, ["faces::through"]) == (changed, [])


def test_a_nest_in_a_loop_takes_a_directive_and_an_array_of_the_module_stays():
    # The loop around the first nest does more than accumulate.
    looped = FACES.replace("if (nx > 1) then", "do nx = 1, 2\n  flows(nx) = 0").replace("end if\n!$fort",
                                                                                      "end do\n!$fort")
    assert [record["line"] for record in lower_element_accumulators(looped, ["faces::through"])[1]] == [22]
    held = FACES.replace("real(8) :: flux(6)\n", "").replace("real(8), allocatable :: u", "real(8) :: flux(6)\n"
                                                                                            "real(8), allocatable :: u")
    assert lower_element_accumulators(held, ["faces::through"]) == (held, [])


MAIN = """program main
use faces
implicit none
real(8) :: flows(2)
integer :: i, j, k
allocate(u(0:8, 7, 5), kinds(0:8, 7, 5))
do k = 1, 5
  do j = 1, 7
    do i = 0, 8
      u(i, j, k) = 0.25d0 * mod(3 * i + 5 * j + 7 * k, 11)
      kinds(i, j, k) = mod(i + j * k, 3) - 1
    end do
  end do
end do
!$fort enter
call through(flows)
!$fort leave
print '(2es25.17)', flows
!$fort close
end program
"""


@pytest.mark.skipif(fortran_compiler() is None, reason="GNU Fortran is required for preprocessing")
def test_both_nests_become_entries_where_the_order_of_sums_is_free(tmp_path):
    module = tmp_path / "faces.f90"
    module.write_text(FACES)
    prepared = prepare(ResidentProject((module,), Selection(("faces::through",), reorder_sums=("*",))),
                       tmp_path / "prepared", fortran=required_fortran())
    assert prepared["selection"]["rejected"] == []
    assert [record["elements"] for record in prepared["element_accumulators"]] == [["flux(We)"], ["flux(ea)"]]
    assert all(record.get("compiled") for record in prepared["reductions"])


@pytest.mark.cuda
def test_the_device_sums_the_faces_as_the_host_does(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "faces.f90", tmp_path / "main.f90"
    module.write_text(FACES)
    source.write_text(MAIN)
    project = ResidentProject((module, source), Selection(("faces::through",), reorder_sums=("*",)))
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(prepared, tmp_path / "built", name="main", programs={"main": source}, fortran=fortran,
                     cxx=host, nvcc=nvcc, architecture=architecture, jobs=min(8, os.cpu_count() or 2))
    environment = {key: value for key, value in os.environ.items() if not key.startswith("FORT_")}
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [subprocess.run([str(binaries[name])], cwd=tmp_path, env={**environment, **extra}, capture_output=True,
                              text=True, timeout=300, check=True)
               for name, extra in (("main", {"FORT_RUNTIME_TRACE": "1"}), ("main-native", {}))]
    # Every term is a multiple of a quarter, so that every order of the sums gives the same values.
    assert outputs[0].stdout == outputs[1].stdout
    assert any(line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
               for line in outputs[0].stderr.splitlines())
