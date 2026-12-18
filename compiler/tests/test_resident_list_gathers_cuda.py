"""
A nest that reads the lists of the elements of a table, at run time: the
values are the native program's, also after the host changes a list.
"""

import os
import subprocess
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import build
from compiler.resident.project import (
    PreparedProject,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.tests.resident_application_support import require_cuda_toolchain
from compiler.tests.test_resident_list_gathers import (
    INTERPOLATING,
    INTERPOLATING_RANK_TWO,
    WALLS,
    WALLS_HELPER,
    WALLS_NESTED_HELPER,
    WALLS_RANK_TWO,
)

pytestmark = pytest.mark.cuda


class _Run(NamedTuple):
    """A run of the program that interpolates, prepared and native."""

    # What ``prepare`` returned.
    prepared: PreparedProject

    # What the prepared build printed, and what the native one did.
    values: str
    native_values: str

    # The runtime's trace of the prepared build, one line an event.
    trace: list[str]


def _run_interpolating(tmp_path, walls, program_text=INTERPOLATING):
    """
    Prepare, build and run the program that interpolates with the module
    ``walls``, beside its native build.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "interpolating.f90"
    module.write_text(walls)
    program.write_text(program_text)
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
        return result

    traced = run("interpolating", FORT_RUNTIME_TRACE="1")
    return _Run(
        prepared,
        traced.stdout,
        run("interpolating-native").stdout,
        traced.stderr.splitlines(),
    )


def _count_launches(trace):
    return sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace
    )


def test_interpolations_from_gathered_lists_are_the_native_ones(tmp_path):
    run = _run_interpolating(tmp_path, WALLS)
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3

    # The three calls run on the device, each from the lists as they are then.
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_a_nest_that_changes_its_lists_unseen_runs_as_it_is_written(
    tmp_path,
):
    # A defined assignment changes a list where the nest names none, and no
    # entry takes it.
    flagging = (
        WALLS.replace(
            "real(8), allocatable :: u(:), w(:)\n",
            dedent("""\
                real(8), allocatable :: u(:), w(:)
                interface assignment(=)
                  module procedure from_flag
                end interface
                """),
        )
        .replace("  real(8) :: s\n", "  real(8) :: s, t\n")
        .replace(
            "w(i) = s\n",
            dedent("""\
                w(i) = s
                t = s > 0
                w(i) = w(i) + t
                """),
        )
        .replace(
            "end module",
            dedent("""\
                subroutine from_flag(r, f)
                  real(8), intent(out) :: r
                  logical, intent(in) :: f
                  r = merge(1d0, 0d0, f)
                  points(4)%ip(1)%coef = points(4)%ip(1)%coef + 1
                end subroutine
                end module"""),
        )
    )
    run = _run_interpolating(tmp_path, flagging)
    assert run.values == run.native_values
    assert [
        record["compiled"] for record in run.prepared["gathered_lists"]
    ] == [False]
    assert _count_launches(run.trace) == 0


def test_rank_two_table_interpolations_are_the_native_ones(tmp_path):
    run = _run_interpolating(tmp_path, WALLS_RANK_TWO, INTERPOLATING_RANK_TWO)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_multiline_list_reference_interpolations_are_the_native_ones(tmp_path):
    multiline = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)% &
                coef * u(points(i)%ip(j)% &
                xi)
        """),
    )
    run = _run_interpolating(tmp_path, multiline)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_helper_list_read_interpolations_are_the_native_ones(tmp_path):
    run = _run_interpolating(tmp_path, WALLS_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nested_element_version_helper_lists_are_the_native_ones(tmp_path):
    run = _run_interpolating(tmp_path, WALLS_NESTED_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])
