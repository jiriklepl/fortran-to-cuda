"""
A nest that reads an array through index values where it writes it through
others, at run time: the values are the native program's, on the device where
no read meets the write of another iteration and on the host where one does.
"""

import os
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import FORTRAN_OPTIONS, build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.test_resident_index_reads import (
    BESIDE,
    CALLER_LOOP,
    CHANGED_BEFORE,
    CHANGES,
    CHANGING,
    DEEPER_READ,
    FIELD_OF_TARGET,
    FILL,
    FLAGGED,
    GUARDED,
    HALVED,
    HELPER_LOOP,
    KEYED_FLAGS,
    MOVED,
    MOVED_BY_DUMMY,
    OFFSET,
    PASSES,
    POINTED,
    POINTED_AT,
    PRIVATE_INDEX,
    REACH,
    READ_PASS,
    SHADOWS,
    UNKEYED,
    WRITE_PASS,
)

pytestmark = pytest.mark.cuda

# Each point writes an even cell from itself and the odd cell on its right.
# Then one point reads the cell that another writes.
MAIN = dedent("""\
    program filling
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
    """)


# The first nest writes each cell, the second reads the next one: joined, the
# read of one iteration would race the write of another.
PASSING = dedent("""\
    program passing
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
    """)


# Odd points have no neighbour on the left, 0; no left names the cell of
# another point.
GUARDING = dedent("""\
    program guarding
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
    """)


# Point i writes cell 2i + 2.
# When the call checks, no point reads a cell that another writes; in the nest,
# every point reads cell 4, which point 1 writes.
SHIFTING = dedent("""\
    program shifting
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
    """)


# Point i writes cell 10i + 100.
# Each call first moves every read 3 cells on: in the first call to 10i + 87,
# which no point writes, and in the second to 10i + 90, the cell of point i - 1.
TWICE = dedent("""\
    program twice
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(10 * n + 200), w(n))
    do i = 1, n
      points(i) = point(10 * i + 100, 10 * i + 84, 0)
    end do
    v = [(dble(i), i = 1, 10 * n + 200)]
    w = 0
    !$fort enter
    call fill()
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes cell 10i + 100, and its left starts at 10i + 84.
# Each round of calls moves every left 3 cells on before it reads: in the first
# round to 10i + 87, which no point writes, and in the second to 10i + 90, the
# cell of point i - 1.
MOVING = dedent("""\
    program moving
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), xis(n), lefts(n), v(10 * n + 200))
    do i = 1, n
      points(i) = point(10 * i + 100, 10 * i + 84, 0)
    end do
    xis = points%xi
    lefts = points%left
    v = [(dble(i), i = 1, 10 * n + 200)]
    !$fort enter
    {calls}
    {calls}
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes cell 2i + 2 and reads cell 2i + 3 + the offset.
# In the first call no point reads a cell that another writes; in the second,
# point i reads the cell of point i + 1.
OFFSETTING = dedent("""\
    program offsetting
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n + 8), w(n), offs(n))
    do i = 1, n
      points(i) = point(2 * i + 2, 2 * i + 3, 0)
    end do
    v = [(dble(i), i = 1, 2 * n + 8)]
    w = 0
    {before}
    !$fort enter
    call fill()
    {between}
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes the cells from 10i + 1 and reads those from 10i - 7, as many
# as the bound says.
# In the first call no point reads a cell that another writes; in the second,
# point i reads cells 10i - 7 and 10i - 6, which point i - 1 writes.
REACHING = dedent("""\
    program reaching
    use walls
    implicit none
    integer :: i, n
    n = 200000
    allocate(points(n), v(10 * n + 20), reaches(n))
    do i = 1, n
      points(i) = point(10 * i, 10 * i - 8, 0)
    end do
    v = [(dble(i), i = 1, 10 * n + 20)]
    {before}
    !$fort enter
    call fill()
    {between}
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes cell 2i + 2 and reads cell 2i + 4, the cell of point i + 1,
# where the chosen flag is set.
# The first flag is set for the even points only, so no point that reads is
# beside one that writes; the second for all, so each reads the cell of the
# next.
FLAGGING = dedent("""\
    program flagging
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n + 8))
    do i = 1, n
      points(i)%xi = 2 * i + 2
      points(i)%left = 2 * i + 4
      points(i)%flags = [merge(1, 0, mod(i, 2) == 0), 1]
    end do
    v = [(dble(i), i = 1, 2 * n + 8)]
    {before}
    !$fort enter
    call fill()
    {between}
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes cell 2i + 2. Half of its left, 2i + 1, is i without the
# fraction, so it reads cell 2i, the cell of point i - 1.
HALVING = dedent("""\
    program halving
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n + 8))
    do i = 1, n
      points(i) = point(2 * i + 2, 2 * i + 1)
    end do
    v = [(dble(i), i = 1, 2 * n + 8)]
    !$fort enter
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


# Point i writes cell 2i + 2 of v and reads cell 2i + 3, which no point
# writes.
# Points 2m - 1 and 2m add to cell m + 2 of w where the chosen flag is set.
# The first flag is set for the even points only, so each point that adds has
# a cell of its own; the second for all, so two points add to each cell.
ADDING = dedent("""\
    program adding
    use walls
    implicit none
    integer :: i, n
    n = 1000000
    allocate(points(n), v(2 * n + 8), w(n + 8))
    do i = 1, n
      points(i)%xi = 2 * i + 2
      points(i)%left = 2 * i + 3
      points(i)%wi = (i + 1) / 2 + 2
      points(i)%flags = [merge(1, 0, mod(i, 2) == 0), 1]
    end do
    v = [(dble(i), i = 1, 2 * n + 8)]
    w = 0
    {before}
    !$fort enter
    call fill()
    {between}
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    print '(a, f24.1)', 'sum of w: ', sum(w)
    !$fort close
    end program
    """)


class Run(NamedTuple):
    """What a program printed, and the trace of its runtime."""

    output: str
    trace: list[str]


class Runs(NamedTuple):
    """The runs of a program and of its native twin."""

    # With the trace of the runtime.
    device: Run

    native: Run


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


def build_and_run(
    tmp_path,
    build_cache,
    module_text,
    program_text,
    *routines,
    fortran_options=FORTRAN_OPTIONS,
):
    """
    Build the program, with ``routines`` selected, and its native twin, with
    the ``fortran_options``, and run both.

    Returns the runs of both.
    """
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, program = tmp_path / "module.f90", tmp_path / "program.f90"
    module.write_text(module_text)
    program.write_text(program_text)
    prepared = prepare(
        ResidentProject((module, program), Selection(routines)),
        tmp_path / "prepared",
        fortran=fortran,
    )
    binaries = build(
        prepared,
        tmp_path / "built",
        name="program",
        programs={"program": program},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
        fortran_options=fortran_options,
    )
    return Runs(
        device=run_program(binaries["program"], FORT_RUNTIME_TRACE="1"),
        native=run_program(binaries["program-native"]),
    )


def list_launches(trace: list[str]) -> list[str]:
    """List the lines of a trace that launch a kernel."""
    return [
        line
        for line in trace
        if line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
    ]


def test_reads_beside_index_writes_are_the_native_ones(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, FILL, MAIN, "walls::fill"
    )
    assert device.output == native.output
    assert len(device.output.splitlines()) == 2

    # The first call, whose points read their own cells, runs on the device.
    # The second, whose point 3 reads the cell that point 2 writes, on the host.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


def test_a_nest_that_only_reads_the_array_runs_after_the_one_that_writes_it(
    tmp_path,
    build_cache,
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        PASSES.format(nests=WRITE_PASS + READ_PASS),
        PASSING,
        "passes::twopass",
    )
    assert device.output == native.output

    # Each nest runs on the device, in a launch of its own.
    launches = list_launches(device.trace)
    assert len(launches) == 2, "\n".join(device.trace[-40:])


def test_a_read_that_its_iteration_skips_keeps_the_nest_on_the_device(
    tmp_path,
    build_cache,
):
    device, native = build_and_run(
        tmp_path, build_cache, GUARDED, GUARDING, "walls::fill"
    )
    assert device.output == native.output

    # A point whose left is 0 does not check it: the nest runs on the device.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


@pytest.mark.parametrize(
    "source",
    [*(CHANGING.format(body=body) for body in CHANGES.values()), PRIVATE_INDEX],
    ids=[*CHANGES, "a private array"],
)
def test_a_nest_that_changes_what_its_check_reads_keeps_the_native_values(
    tmp_path, source, build_cache
):
    device, native = build_and_run(
        tmp_path, build_cache, source, SHIFTING, "walls::fill"
    )
    assert device.output == native.output

    # A check before the nest would pass, and the reads of cell 4 race the
    # write of point 1: the nest runs on the host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


@pytest.mark.parametrize(
    ("module", "program", "routines"),
    [
        (CHANGED_BEFORE, TWICE, ("walls::fill",)),
        *(
            (
                MOVED.format(routines=moved.routines),
                MOVING.format(calls=moved.calls),
                ("walls::shift", "walls::fill"),
            )
            for moved in MOVED_BY_DUMMY.values()
        ),
    ],
    ids=["in the routine", *MOVED_BY_DUMMY],
)
def test_reads_that_an_entry_moves_keep_the_native_values(
    tmp_path, module, program, routines, build_cache
):
    device, native = build_and_run(
        tmp_path, build_cache, module, program, *routines
    )
    assert device.output == native.output

    # The nest that moves the reads runs on the device in both rounds.
    # The one that reads runs there in the first round.
    # In the second, its check runs again after the move, and its reads race
    # the writes of other points: it runs on the host.
    launches = list_launches(device.trace)
    assert len(launches) == 3, "\n".join(device.trace[-40:])


# The program that changes what each module of ``UNKEYED`` reads.
CHANGING_PROGRAMS = {OFFSET: OFFSETTING, REACH: REACHING, FLAGGED: FLAGGING}


@pytest.mark.parametrize(
    ("module", "unkeyed"),
    [
        (module, unkeyed)
        for module, table in UNKEYED.items()
        for unkeyed in table.values()
    ],
    ids=[name for table in UNKEYED.values() for name in table],
)
def test_a_read_through_what_the_check_does_not_key_keeps_the_native_values(
    tmp_path, module, unkeyed, build_cache
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        unkeyed.write_into(module),
        CHANGING_PROGRAMS[module].format(
            before=unkeyed.before, between=unkeyed.between
        ),
        "walls::fill",
    )
    assert device.output == native.output

    # A check kept from the first call would pass the second, whose reads race
    # the writes of other points: the nest runs on the host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


@pytest.mark.parametrize("keyed", KEYED_FLAGS.values(), ids=list(KEYED_FLAGS))
def test_a_read_under_a_condition_that_the_host_changes_keeps_the_native_values(
    tmp_path, keyed, build_cache
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        keyed.write_into(FLAGGED),
        FLAGGING.format(before=keyed.before, between=keyed.between),
        "walls::fill",
    )
    assert device.output == native.output

    # The first call, whose points that read are beside none that writes, runs
    # on the device.
    # The second checks again, and its reads race the writes of other points: it
    # runs on the host.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


def test_writes_beside_a_read_that_the_host_moves_keep_the_native_values(
    tmp_path,
    build_cache,
):
    keyed = KEYED_FLAGS["an integer scalar in a condition"]
    device, native = build_and_run(
        tmp_path,
        build_cache,
        keyed.write_into(BESIDE),
        ADDING.format(before=keyed.before, between=keyed.between),
        "walls::fill",
    )
    assert device.output == native.output

    # The first call, whose points that add have each a cell of their own, runs
    # on the device.
    # The second checks again, and two points add to each cell: it runs on the
    # host.
    launches = list_launches(device.trace)
    assert len(launches) == 1, "\n".join(device.trace[-40:])


def test_a_forwarded_scalar_that_drops_a_fraction_keeps_the_native_values(
    tmp_path,
    build_cache,
):
    device, native = build_and_run(
        tmp_path, build_cache, HALVED, HALVING, "walls::fill"
    )
    assert device.output == native.output

    # A check that reads the value with its fraction would look at cell
    # 2i + 1, which no point writes: the nest runs on the host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


def test_a_name_that_a_construct_declares_keeps_the_native_values(
    tmp_path,
    build_cache,
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        SHADOWS["an integer of the routine"],
        OFFSETTING.format(before="moved = 0.2d0", between="moved = 0.8d0"),
        "walls::fill",
    )
    assert device.output == native.output

    # A check that takes the name for the integer would keep its answer from
    # the first call, while the offset goes from 0 to 1: the nest runs on the
    # host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


# The reader of a field of an array with the TARGET attribute ran on the host
# before its reads were refused, too: that case is checked at preparation only.
POINTED_AT_RUN_TIME = {
    name: pointed
    for name, pointed in POINTED_AT.items()
    if name != FIELD_OF_TARGET
}


@pytest.mark.parametrize(
    "pointed", POINTED_AT_RUN_TIME.values(), ids=list(POINTED_AT_RUN_TIME)
)
def test_reads_that_a_pointer_moves_keep_the_native_values(
    tmp_path, pointed, build_cache
):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        POINTED.format(routines=pointed.routines),
        MOVING.format(calls=pointed.calls),
        "walls::fill",
    )
    assert device.output == native.output

    # A check kept from the first round would pass the second, whose reads race
    # the writes of other points: the routine that reads runs on the host.
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


CALLING_IN_LOOP = dedent("""\
    program calling_in_loop
    use walls
    implicit none
    integer :: i, n
    n = 100
    allocate(cells(n), lefts(n), cnt(n), v(4 * n + 4))
    do i = 1, n
      cells(i) = 4 * i - 3
      lefts(i) = 4 * i - 1
      cnt(i) = i
    end do
    v = [(dble(i), i = 1, 4 * n + 4)]
    !$fort enter
    call fill()
    !$fort leave
    print '(a, f24.1)', 'sum of v: ', sum(v)
    !$fort close
    end program
    """)


def test_caller_loop_keeps_scalar_checked_nest_on_host(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path,
        build_cache,
        CALLER_LOOP,
        CALLING_IN_LOOP,
        "walls::inner",
        "walls::fill",
    )
    assert device.output == native.output
    launches = list_launches(device.trace)
    assert not launches, "\n".join(device.trace[-40:])


# Three calls: disjoint reads (device), own-iteration read (device), and
# cross-iteration read (host).
DEEPER_READING = dedent("""\
    program deeper_reading
    use walls
    implicit none
    integer :: i
    allocate(points(8), nb(2, 8), v(20))
    v = [(0.5d0 * i, i = 1, 20)]
    do i = 1, 8
      points(i) = point(2 * i)
      nb(1, i) = 2 * i - 1
      nb(2, i) = 2 * i + 1
    end do
    !$fort enter
    call fill()
    !$fort leave
    print '(20f8.3)', v
    nb(1, 3) = points(3)%xi
    !$fort enter
    call fill()
    !$fort leave
    print '(20f8.3)', v
    nb(1, 3) = points(2)%xi
    !$fort enter
    call fill()
    !$fort leave
    print '(20f8.3)', v
    !$fort close
    end program
    """)


def test_read_one_loop_deeper_than_write_runs_and_falls_back(
    tmp_path, build_cache
):
    device, native = build_and_run(
        tmp_path, build_cache, DEEPER_READ, DEEPER_READING, "walls::fill"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 2


HELPER_NEAR = FILL.replace(
    "(v(points(i)%left) + ", "(near(v, points(i)%left) + "
).replace(
    "end module",
    dedent("""\
        pure real(8) function near(f, k)
          real(8), intent(in) :: f(:)
          integer, intent(in) :: k
          near = f(k)
        end function
        end module"""),
)

HELPER_NEAR_MAIN = dedent("""\
    program helper_near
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
    points(3)%left = points(3)%xi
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
    """)

HELPER_LOOP_NON_ONE = dedent("""\
    program helper_loop_non_one
    use walls
    implicit none
    integer :: i
    allocate(points(8), nb(2, 8), v(-2:20))
    v = [(0.5d0 * i, i = -2, 20)]
    do i = 1, 8
      points(i) = point(2 * i)
      nb(1, i) = 2 * i + 2
      nb(2, i) = 2 * i + 4
    end do
    !$fort enter
    call fill()
    !$fort leave
    print '(23f8.3)', v
    nb(1, 3) = points(3)%xi - lbound(v, 1) + 1
    !$fort enter
    call fill()
    !$fort leave
    print '(23f8.3)', v
    nb(1, 3) = points(2)%xi - lbound(v, 1) + 1
    !$fort enter
    call fill()
    !$fort leave
    print '(23f8.3)', v
    !$fort close
    end program
    """)


def test_helper_read_runs_and_falls_back(tmp_path, build_cache):
    device, native = build_and_run(
        tmp_path, build_cache, HELPER_NEAR, HELPER_NEAR_MAIN, "walls::fill"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 2


def test_helper_loop_read_with_non_one_lower_bound_runs_and_falls_back(
    tmp_path, build_cache
):
    device, native = build_and_run(
        tmp_path, build_cache, HELPER_LOOP, HELPER_LOOP_NON_ONE, "walls::fill"
    )
    assert device.output == native.output
    assert len(list_launches(device.trace)) == 2
