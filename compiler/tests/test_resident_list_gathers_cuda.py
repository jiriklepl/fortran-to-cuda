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
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.test_resident_list_gathers import (
    DUMMY_TABLE,
    ELEMENT_DRIVER,
    ELEMENT_WALLS,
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


def _run_interpolating(
    tmp_path,
    build_cache,
    walls,
    program_text=INTERPOLATING,
    *,
    also_select=(),
    driver=None,
):
    """
    Prepare, build and run the program that interpolates with the module
    ``walls``, beside its native build.

    A ``driver``, the source of a module ``driver``, holds the selected
    ``interpolate`` in place of ``walls``.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "walls.f90", tmp_path / "interpolating.f90"
    module.write_text(walls)
    program.write_text(program_text)
    modules, selected = (module,), "walls::interpolate"
    if driver is not None:
        (tmp_path / "driver.f90").write_text(driver)
        modules, selected = (
            (module, tmp_path / "driver.f90"),
            "driver::interpolate",
        )
    prepared = prepare(
        ResidentProject(
            (*modules, program), Selection((selected, *also_select))
        ),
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


def test_interpolations_from_gathered_lists_are_the_native_ones(
    tmp_path, build_cache
):
    run = _run_interpolating(tmp_path, build_cache, WALLS)
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3

    # The three calls run on the device, each from the lists as they are then.
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_a_nest_that_changes_its_lists_unseen_runs_as_it_is_written(
    tmp_path,
    build_cache,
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
    run = _run_interpolating(tmp_path, build_cache, flagging)
    assert run.values == run.native_values
    assert [
        record["compiled"] for record in run.prepared["gathered_lists"]
    ] == [False]
    assert _count_launches(run.trace) == 0


def test_rank_two_table_interpolations_are_the_native_ones(
    tmp_path, build_cache
):
    run = _run_interpolating(
        tmp_path, build_cache, WALLS_RANK_TWO, INTERPOLATING_RANK_TWO
    )
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_multiline_list_reference_interpolations_are_the_native_ones(
    tmp_path, build_cache
):
    multiline = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)% &
                coef * u(points(i)%ip(j)% &
                xi)
        """),
    )
    run = _run_interpolating(tmp_path, build_cache, multiline)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_helper_list_read_interpolations_are_the_native_ones(
    tmp_path, build_cache
):
    run = _run_interpolating(tmp_path, build_cache, WALLS_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nested_element_version_helper_lists_are_the_native_ones(
    tmp_path, build_cache
):
    run = _run_interpolating(tmp_path, build_cache, WALLS_NESTED_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_element_helper_of_another_source_interpolations_are_the_native_ones(
    tmp_path, build_cache
):
    program = INTERPOLATING.replace("use walls\n", "use walls\nuse driver\n")
    run = _run_interpolating(
        tmp_path,
        build_cache,
        ELEMENT_WALLS,
        program.replace("call interpolate()", "call interpolate(u)"),
        driver=ELEMENT_DRIVER,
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
    tmp_path, build_cache
):
    program = dedent("""\
        program repeated
        use walls
        implicit none
        integer :: i, j, step
        allocate(points(6), u(12), w(6))
        u = [(0.5d0 * i, i = 1, 12)]
        do i = 1, 6
          points(i)%n = mod(i, 3) + 1
          allocate(points(i)%ip(points(i)%n))
          do j = 1, points(i)%n
            points(i)%ip(j) = stencil_point(1 + mod(i + 2 * j, 12), 0.25d0 * (i + j))
          end do
        end do
        !$fort enter
        do step = 1, 10
          call interpolate()
        end do
        !$fort leave
        print '(6f10.4)', w
        !$fort close
        end program
        """)
    run = _run_interpolating(tmp_path, build_cache, WALLS, program)
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 10, "\n".join(run.trace[-40:])

    # One upload each for u, points%n, start1, coef, and xi across all 10 calls.
    assert _count_uploads(run.trace) == 5, "\n".join(
        line for line in run.trace if "upload" in line
    )


def test_refreshing_one_gather_does_not_invalidate_another(
    tmp_path, build_cache
):
    loop = WALLS[WALLS.index("  do i =") : WALLS.index("end subroutine")]
    walls = WALLS.replace("end subroutine", loop + "end subroutine")
    program = dedent("""\
        program repeated
        use walls
        implicit none
        integer :: step
        allocate(points(1), u(1), w(1))
        u = 2
        points(1)%n = 1
        allocate(points(1)%ip(2))
        points(1)%ip = stencil_point(1, 0.25d0)
        !$fort enter
        call interpolate()
        points(1)%n = 2
        do step = 1, 5
          call interpolate()
        end do
        !$fort leave
        print '(f10.4)', w
        !$fort close
        end program
        """)
    run = _run_interpolating(tmp_path, build_cache, walls, program)
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 12

    # Each gather uploads three copies twice. The entries share u and n,
    # and the write to points invalidates n once.
    assert _count_uploads(run.trace) == 15


def test_host_mutations_in_one_stay_without_bound_element_field(
    tmp_path, build_cache
):
    walls = dedent("""\
        module walls
        implicit none
        type stencil_point
          integer :: xi
          real(8) :: coef
        end type
        type point
          type(stencil_point), allocatable :: ip(:)
        end type
        type(point), allocatable :: points(:)
        real(8), allocatable :: u(:), w(:)
        integer :: count_n, n_points
        contains
        subroutine interpolate()
          integer :: i, j
          real(8) :: s
          do i = 1, n_points
            s = 0
            do j = 1, count_n
              s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
            end do
            w(i) = s
          end do
        end subroutine
        subroutine mutate_points()
          points(3)%ip(1)%coef = 5.0d0
        end subroutine
        subroutine run_stay()
          !$fort enter
          call interpolate()
          !$fort observe(w)
          print '(4f10.4)', w
          points(2)%ip(1)%coef = 4.0d0
          call interpolate()
          !$fort observe(w)
          print '(4f10.4)', w
          deallocate(points(1)%ip)
          allocate(points(1)%ip(2))
          points(1)%ip = [stencil_point(3, 1.5d0), stencil_point(4, 2.5d0)]
          call interpolate()
          !$fort observe(w)
          print '(4f10.4)', w
          call mutate_points()
          call interpolate()
          !$fort leave
          print '(4f10.4)', w
          !$fort close
        end subroutine
        end module
        """)
    program = dedent("""\
        program mutate_in_stay
        use walls
        implicit none
        integer :: i, j
        count_n = 2
        n_points = 4
        allocate(points(4), u(8), w(4))
        u = [(0.5d0 * i, i = 1, 8)]
        do i = 1, 4
          allocate(points(i)%ip(2))
          do j = 1, 2
            points(i)%ip(j) = stencil_point(1 + mod(i + j, 8), 0.25d0 * (i + j))
          end do
        end do
        call run_stay()
        end program
        """)
    run = _run_interpolating(
        tmp_path, build_cache, walls, program, also_select=("walls::run_stay",)
    )
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 4


def test_dummy_table_refreshes_when_different_tables_passed(
    tmp_path, build_cache
):
    program = dedent("""\
        program two_tables
        use walls
        implicit none
        type(point), allocatable :: a(:), b(:)
        integer :: i
        allocate(a(3), b(3), u(6), w(3))
        u = [(1.0d0 * i, i = 1, 6)]
        do i = 1, 3
          a(i)%n = 1
          b(i)%n = 1
          allocate(a(i)%ip(1), b(i)%ip(1))
          a(i)%ip(1) = stencil_point(i, 1.0d0)
          b(i)%ip(1) = stencil_point(i + 3, 2.0d0)
        end do
        !$fort enter
        call interpolate(a)
        !$fort observe(w)
        print '(3f8.2)', w
        call interpolate(b)
        !$fort leave
        print '(3f8.2)', w
        !$fort close
        end program
        """)
    run = _run_interpolating(tmp_path, build_cache, DUMMY_TABLE, program)
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 2


def test_table_built_anew_where_the_last_one_stood_is_gathered_again(
    tmp_path, build_cache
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
        tmp_path, build_cache, walls, program, also_select=("walls::drive",)
    )
    assert (
        "host_gives_elements"
        in (tmp_path / "prepared/sources/walls.f90").read_text()
    )
    assert run.values == run.native_values
    assert _count_launches(run.trace) == 2


def test_entry_writing_gathered_field_refuses_gather_and_matches_native(
    tmp_path,
    build_cache,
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
    program = dedent("""\
        program writer
        use walls
        implicit none
        integer :: i, j
        allocate(points(4), u(8), w(4))
        u = [(0.5d0 * i, i = 1, 8)]
        do i = 1, 4
          points(i)%n = 2
          allocate(points(i)%ip(2))
          do j = 1, 2
            points(i)%ip(j) = stencil_point(1 + mod(i + j, 8), 0.25d0 * (i + j))
          end do
        end do
        !$fort enter
        call interpolate()
        call update_coefs()
        call interpolate()
        !$fort leave
        print '(4f10.4)', w
        !$fort close
        end program
        """)
    run = _run_interpolating(
        tmp_path,
        build_cache,
        walls,
        program,
        also_select=("walls::update_coefs",),
    )
    assert [r["compiled"] for r in run.prepared["gathered_lists"]] == [False]
    assert run.values == run.native_values
