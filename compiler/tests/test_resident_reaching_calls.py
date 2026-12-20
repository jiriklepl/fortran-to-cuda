"""
A host statement whose calls come to entries keeps the values on the device
where all it does with the arrays entries keep is read them, or hand them whole
to routines that see to their own.
"""

import os
import subprocess
from textwrap import dedent

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

FLOW = RESIDENT / "reaching_calls/flow/flow.f90"

MAIN = RESIDENT / "reaching_calls/flow/main.f90"

SELECTED = ("flow::axpy", "flow::grow", "flow::total", "flow::stage")


def _read_audit(tmp_path, **options):
    source = FLOW
    prepared = prepare(
        ResidentProject((source,), Selection(SELECTED), **options),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    return {
        (item["procedure"], item["text"]): (item["access"], item["arrays"])
        for item in prepared["audit"]
    }


def test_function_referenced_without_arguments_is_call(tmp_path):
    audit = _read_audit(tmp_path)

    # total's entry needs w on the device, and the statement writes w once it
    # returns: no hand-over of w to the host covers that.
    assert audit["flow::stage", "w(2) = total()"] == ("leave", ["w"])


def test_array_statement_only_reads_comes_back_before_its_calls_and_stay_goes_on(
    tmp_path,
):
    audit = _read_audit(tmp_path)

    # beta(k) is read for the argument before axpy runs; u and w are axpy's.
    assert audit["flow::stage", "CALL axpy(u, w, beta(k))"] == (
        "arrays",
        ["beta"],
    )


def test_array_that_host_code_behind_call_reads_ends_stay(tmp_path):
    audit = _read_audit(tmp_path, follow=False)

    # peek reads beta after its entry ran, where the call cannot see when.
    assert audit["flow::stage", "CALL peek(k)"][0] == "leave"


@pytest.mark.cuda
def test_values_statement_reads_before_its_calls_are_newest(
    tmp_path, resident_builder
):
    module, source = FLOW, MAIN
    project = ResidentProject(
        (module, source), Selection(SELECTED, minimum_nests=3)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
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
        return result.stdout

    # grow changes beta on the device in every stage; the argument of the next
    # call reads it on the host.
    assert run("main") == run("main-native")


PARTS = dedent("""\
    module parts
    implicit none
    contains
    subroutine double(v)
    real(8), intent(inout) :: v(:)
    integer :: i
    do i = 1, size(v)
      v(i) = 2 * v(i)
    end do
    end subroutine
    subroutine triple(v, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: v(n)
    integer :: i
    do i = 1, n
      v(i) = 3 * v(i)
    end do
    end subroutine
    subroutine run(line, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: line(:)
    call double(line)
    call double(line(2:n-1))
    call double(line(1:n:2))
    call triple(line(2:n-1), n-2)
    end subroutine
    end module
    """)


def test_assumed_shape_dummy_keeps_section_on_device(
    tmp_path,
):
    source = tmp_path / "parts.f90"
    source.write_text(PARTS)
    prepared = prepare(
        ResidentProject((source,), Selection(("parts::*",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # double's entry binds the part, or gives the values back first and runs its
    # loop where it cannot: the stay goes on.
    # triple's dummy of explicit shape may get a copy of the section, made from
    # host memory.
    assert audit == {"CALL triple(line(2 : n - 1), n - 2)": "leave"}


HELD = RESIDENT / "reaching_calls/held/held.f90"

HELD_MAIN = RESIDENT / "reaching_calls/held/main.f90"


def test_array_component_passed_whole_belongs_to_routine(tmp_path):
    source = HELD
    prepared = prepare(
        ResidentProject((source,), Selection(("held::*",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # A component of an object stands in memory as an array does: handed whole,
    # or as a section that a dummy of assumed shape takes where it stands, it is
    # double's, as a whole array would be.
    assert audit == {"CALL triple(current % other(2 : n - 1), n - 2)": "leave"}


@pytest.mark.cuda
def test_array_component_handed_whole_keeps_its_newest_values(
    tmp_path, resident_builder
):
    module, source = HELD, HELD_MAIN
    project = ResidentProject(
        (module, source), Selection(("held::*",), minimum_nests=1)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
    )

    def run(name):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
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
        return result.stdout

    assert run("main") == run("main-native")
