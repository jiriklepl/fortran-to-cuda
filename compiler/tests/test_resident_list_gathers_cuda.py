"""
A nest that reads the lists of the elements of a table, at run time: the
values are the native program's, also after the host changes a list.
"""

import os
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import (
    PreparedProject,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.tests.source_paths import RESIDENT, resolve_source
from compiler.tests.test_resident_list_gathers import (
    DUMMY_TABLE,
    ELEMENT_DRIVER_SOURCE,
    ELEMENT_WALLS_SOURCE,
    INTERPOLATING,
    INTERPOLATING_RANK_TWO,
    WALLS,
    WALLS_HELPER_SOURCE,
    WALLS_RANK_TWO_SOURCE,
    WALLS_SOURCE,
)

pytestmark = pytest.mark.cuda

WALLS_NESTED_HELPER = RESIDENT / "list_gathers/nested_helper.f90"


class _Run(NamedTuple):
    """A run of the program that interpolates, prepared and native."""

    # What ``prepare`` returned.
    prepared: PreparedProject

    # What the prepared build printed, and what the native one did.
    values: str
    native_values: str

    # The runtime's trace of the prepared build, one line an event.
    trace: list[str]


def _run_interpolating(
    tmp_path,
    resident_builder,
    walls: Path | str,
    program_text: Path | str = INTERPOLATING,
    *,
    also_select=(),
    driver: Path | None = None,
):
    """
    Prepare, build and run the program that interpolates with the module
    ``walls``, beside its native build.

    A ``driver``, the source of a module ``driver``, holds the selected
    ``interpolate`` in place of ``walls``.
    """
    module = resolve_source(walls, tmp_path / "walls.f90")
    program = resolve_source(program_text, tmp_path / "interpolating.f90")
    modules, selected = (module,), "walls::interpolate"
    if driver is not None:
        modules, selected = (module, driver), "driver::interpolate"
    prepared = prepare(
        ResidentProject(
            (*modules, program), Selection((selected, *also_select))
        ),
        tmp_path / "prepared",
        fortran=resident_builder.get_fortran(),
    )
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="interpolating",
        programs={"interpolating": program},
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


def test_interpolations_from_gathered_lists_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(tmp_path, resident_builder, WALLS_SOURCE)
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3

    # The three calls run on the device, each from the lists as they are then.
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nest_that_changes_its_lists_unseen_runs_as_it_is_written(
    tmp_path,
    resident_builder,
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
    run = _run_interpolating(tmp_path, resident_builder, flagging)
    assert run.values == run.native_values
    assert [
        record["compiled"] for record in run.prepared["gathered_lists"]
    ] == [False]
    assert _count_launches(run.trace) == 0


def test_rank_two_table_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        WALLS_RANK_TWO_SOURCE,
        INTERPOLATING_RANK_TWO,
    )
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_multiline_list_reference_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    multiline = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)% &
                coef * u(points(i)%ip(j)% &
                xi)
        """),
    )
    run = _run_interpolating(tmp_path, resident_builder, multiline)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_helper_list_read_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(tmp_path, resident_builder, WALLS_HELPER_SOURCE)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nested_element_version_helper_lists_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(tmp_path, resident_builder, WALLS_NESTED_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_element_helper_of_another_source_interpolations_are_native(
    tmp_path, resident_builder
):
    program = INTERPOLATING.read_text().replace(
        "use walls\n", "use walls\nuse driver\n"
    )
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        ELEMENT_WALLS_SOURCE,
        program.replace("call interpolate()", "call interpolate(u)"),
        driver=ELEMENT_DRIVER_SOURCE,
    )
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["pp%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def _count_uploads(trace):
    return sum(line.startswith("FORT_SCOPED upload ") for line in trace)


def test_repeated_calls_without_list_change_upload_copies_once(
    tmp_path, resident_builder
):
    program = RESIDENT / "list_gathers/repeated_calls.f90"
    run = _run_interpolating(tmp_path, resident_builder, WALLS_SOURCE, program)
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 10, "\n".join(run.trace[-40:])

    # One upload each for u, points%n, start1, coef, and xi across all 10 calls.
    assert _count_uploads(run.trace) == 5, "\n".join(
        line for line in run.trace if "upload" in line
    )


def test_refreshing_one_gather_does_not_invalidate_another(
    tmp_path, resident_builder
):
    loop = WALLS[WALLS.index("  do i =") : WALLS.index("end subroutine")]
    walls = WALLS.replace("end subroutine", loop + "end subroutine")
    program = RESIDENT / "list_gathers/repeated.f90"
    run = _run_interpolating(tmp_path, resident_builder, walls, program)
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 12

    # Each gather uploads three copies twice. The entries share u and n,
    # and the write to points invalidates n once.
    assert _count_uploads(run.trace) == 15


def test_host_mutations_in_one_stay_without_bound_element_field(
    tmp_path, resident_builder
):
    walls = RESIDENT / "list_gathers/mutate_in_stay/walls.f90"
    program = RESIDENT / "list_gathers/mutate_in_stay/main.f90"
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::run_stay",),
    )
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 4


def test_dummy_table_refreshes_when_different_tables_passed(
    tmp_path, resident_builder
):
    program = RESIDENT / "list_gathers/two_tables.f90"
    run = _run_interpolating(tmp_path, resident_builder, DUMMY_TABLE, program)
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 2


def test_table_built_anew_where_last_one_stood_is_gathered_again(
    tmp_path, resident_builder
):
    # Each step builds its table while it has none, and the table goes at the
    # end of the step: the next one may stand at the same address with the
    # same bounds.
    walls = DUMMY_TABLE.replace(
        "end module",
        dedent("""\
            subroutine step(v)
              real(8), intent(in) :: v
              type(point), allocatable :: a(:)
              call build(a, v)
              call interpolate(a)
            end subroutine
            subroutine build(t, v)
              type(point), allocatable, intent(inout) :: t(:)
              real(8), intent(in) :: v
              integer :: i
              allocate(t(3))
              do i = 1, 3
                t(i)%n = 1
                allocate(t(i)%ip(1))
                t(i)%ip(1) = stencil_point(i, v)
              end do
            end subroutine
            subroutine drive()
              !$fort enter
              call step(1.0d0)
              !$fort observe(w)
              print '(3f8.2)', w
              call step(2.0d0)
              !$fort leave
              print '(3f8.2)', w
            end subroutine
            end module"""),
    )
    program = dedent("""\
        program rebuilt
        use walls
        implicit none
        integer :: i
        allocate(u(6), w(3))
        u = [(1.0d0 * i, i = 1, 6)]
        call drive()
        !$fort close
        end program
        """)
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::drive",),
    )
    assert (
        "host_gives_elements"
        in (tmp_path / "prepared/sources/walls.f90").read_text()
    )
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 2


def test_entry_writing_gathered_field_refuses_gather_and_matches_native(
    tmp_path,
    resident_builder,
):
    walls = WALLS.replace(
        "end module",
        dedent("""\
            subroutine update_coefs()
              integer :: j
              do j = 1, size(points(1)%ip)
                points(1)%ip(j)%coef = 2.0d0 * points(1)%ip(j)%coef
              end do
            end subroutine
            end module"""),
    )
    program = RESIDENT / "list_gathers/writer.f90"
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::update_coefs",),
    )
    assert [r["compiled"] for r in run.prepared["gathered_lists"]] == [False]
    assert run.values == run.native_values
