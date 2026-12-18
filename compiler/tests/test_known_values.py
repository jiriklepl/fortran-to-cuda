"""
A nest that writes the elements where an integer mask says one thing and reads
those where it says another is independent: an element it writes is never one
it reads, whatever the mask holds.
Assignments whose values nothing reads go first, with the arrays they read, once
the function is checked as written.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.analysis import ParallelizationError, build_execution_plan
from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.frontend import lower_file
from compiler.ir import CompilationError, format_ir
from compiler.transforms import optimize_function
from compiler.transforms.dead import drop_dead_assignments

NEIGHBOURS = [
    ("i-1,j,k", "i>2"),
    ("i+1,j,k", "i<nx"),
    ("i,j-1,k", "j>2"),
    ("i,j+1,k", "j<ny"),
    ("i,j,k-1", "k>2"),
    ("i,j,k+1", "k<nz"),
]


def write_fill_source(
    read: str = "<=0", join: str = ".and.", extra: str = ""
) -> str:
    """
    Write a module whose entry gives each solid cell the mean of its free
    neighbours.

    A cell is solid where `mask > 0`.
    Where a solid cell has no free neighbour, the entry computes a sum that
    nothing reads.
    `read` is the test of a neighbour's mask that makes it free, `join` joins
    that test to the test of the edge, and `extra` holds lines that come first
    where a cell is solid.
    """
    free = "".join(
        f"""          if ({condition} {join} mask({element}){read}) then
            t = t + a({element})
            n = n + 1
          end if
"""
        for element, condition in NEIGHBOURS
    )
    every = "".join(
        f"""            if ({condition}) then
              t = t + a({element})
              n = n + 1
            end if
"""
        for element, condition in NEIGHBOURS
    )
    return dedent("""\
        module fill
        contains
        subroutine entry(a, mask, nx, ny, nz)
          real(8), intent(inout) :: a(:,:,:)
          integer, intent(inout) :: mask(:,:,:)
          integer, intent(in) :: nx, ny, nz
          integer :: i, j, k, n
          real(8) :: t
          do k = 2, nz
            do j = 2, ny
              do i = 2, nx
                if (mask(i,j,k)>0) then
        {extra}          t = 0
                  n = 0
        {free}          if (n>0) then
                    a(i,j,k) = t / n
                  else
                    t = 0
                    n = 0
        {every}          end if
                end if
              end do
            end do
          end do
        end subroutine
        end module
        """).format(extra=extra, free=free, every=every)


def lower_source(tmp_path: Path, source: str):
    path = tmp_path / "source.f90"
    path.write_text(source)
    return lower_file(path, "entry")


def test_the_sums_that_nothing_reads_go(tmp_path: Path) -> None:
    function = lower_source(tmp_path, write_fill_source())
    text = format_ir(drop_dead_assignments(function))

    # What is left reads the neighbours only where they are free.
    assert text.count("fort_v0_a(") == 7
    assert "else" not in text
    unchanged = lower_source(
        tmp_path,
        write_fill_source().replace(
            "a(i,j,k) = t / n", "a(i,j,k) = t / n + mask(i,j,k)"
        ),
    )
    assert drop_dead_assignments(
        drop_dead_assignments(unchanged)
    ) == drop_dead_assignments(unchanged)


def test_a_nest_that_writes_where_the_mask_reads_elsewhere_is_one_region(
    tmp_path: Path,
) -> None:
    _function, plan = optimize_function(
        lower_source(tmp_path, write_fill_source())
    )
    (region,) = plan.regions
    assert len(region.loops) == 3


@pytest.mark.parametrize(
    "source",
    [
        # It reads solid neighbours, which it may write.
        write_fill_source(read=">0"),
        # A neighbour is read where it is free or at the edge: that says nothing
        # of its value.
        write_fill_source(join=".or."),
        # It writes the mask, which then says nothing of what it held before.
        write_fill_source(extra="          mask(i,j,k) = 1\n"),
    ],
)
def test_what_does_not_tell_the_elements_apart_leaves_the_nest_dependent(
    tmp_path: Path, source: str
) -> None:
    with pytest.raises(ParallelizationError, match="Cannot parallelize"):
        optimize_function(lower_source(tmp_path, source))


def write_dead_assignment_source(value: str) -> str:
    """
    Write a module whose entry fills an array and gives `value` to a scalar `t`
    that nothing reads.

    The scalar `k` is never given a value.
    """
    return dedent(f"""\
        module unused
        implicit none
        contains
        subroutine entry(a)
          integer, intent(inout) :: a(:)
          integer :: i, k, t
          do i = 1, 4
            a(i) = i
            t = {value}
          end do
        end subroutine
        end module
        """)


@pytest.mark.parametrize("opt_level", [0, 1])
def test_a_dead_assignment_that_reads_an_undefined_scalar_is_an_error(
    tmp_path: Path, opt_level: int
) -> None:
    function = lower_source(tmp_path, write_dead_assignment_source("k"))
    message = "Scalar 'k' is read before its per-iteration definition"
    with pytest.raises(CompilationError, match=message) as planning:
        build_execution_plan(function)

    # Nothing reads `t`, so preparing drops its assignment, but it still reports
    # the read of `k` as planning does.
    with pytest.raises(CompilationError) as preparing:
        prepare_function(function, options=CompilerOptions(opt_level=opt_level))
    assert type(preparing.value) is type(planning.value)
    assert str(preparing.value) == str(planning.value)


def test_a_valid_dead_assignment_is_dropped_before_the_nest_is_proved(
    tmp_path: Path,
) -> None:
    # Each iteration reads the element that the next one writes: as written, the
    # nest is no region.
    function = lower_source(tmp_path, write_dead_assignment_source("a(i + 1)"))
    with pytest.raises(ParallelizationError, match="WAR"):
        build_execution_plan(function)

    _function, plan = prepare_function(function)
    assert len(plan.regions) == 1


MODULE = dedent("""\
    module cells
    implicit none
    real(8), allocatable :: a(:,:,:)
    integer, allocatable :: mask(:,:,:)
    contains
    subroutine smooth()
    integer :: i, j, k, n
    real(8) :: t
    do k = 2, size(a, 3) - 1
      do j = 2, size(a, 2) - 1
        do i = 1, size(a, 1) - 2
          if (mask(i,j,k) > 0) then
            t = 0
            n = 0
            if (mask(i-1,j,k) <= 0) then
              t = t + a(i-1,j,k)
              n = n + 1
            end if
            if (mask(i+1,j,k) <= 0) then
              t = t + a(i+1,j,k)
              n = n + 1
            end if
            if (mask(i,j-1,k) <= 0) then
              t = t + a(i,j-1,k)
              n = n + 1
            end if
            if (mask(i,j+1,k) <= 0) then
              t = t + a(i,j+1,k)
              n = n + 1
            end if
            if (mask(i,j,k-1) <= 0) then
              t = t + a(i,j,k-1)
              n = n + 1
            end if
            if (mask(i,j,k+1) <= 0) then
              t = t + a(i,j,k+1)
              n = n + 1
            end if
            if (n > 0) then
              a(i,j,k) = t / n
            else
              t = a(i-1,j,k) + a(i+1,j,k)
            end if
          end if
        end do
      end do
    end do
    end subroutine
    end module
    """)

MAIN = dedent("""\
    program main
    use cells
    implicit none
    integer :: i, j, k
    allocate(a(0:11, 9, 8), mask(0:11, 9, 8))  ! the first axis starts at 0
    do k = 1, 8
      do j = 1, 9
        do i = 0, 11
          a(i, j, k) = sin(0.3d0 * i + 0.7d0 * j + 1.1d0 * k)
          mask(i, j, k) = mod(i * i + 3 * j + 5 * k, 4) - 1
        end do
      end do
    end do
    !$fort enter
    call smooth()
    !$fort leave
    print '(es25.17)', sum(a), sum(a * a)
    !$fort close
    end program
    """)


@pytest.mark.cuda
def test_the_device_fills_the_masked_cells_as_the_source_does(
    tmp_path: Path,
    build_cache,
) -> None:
    import os
    import subprocess

    from compiler.resident.build import build
    from compiler.resident.project import ResidentProject, Selection, prepare
    from compiler.tests.resident_application_support import (
        count_build_jobs,
        require_cuda_toolchain,
    )

    nvcc, host, fortran, architecture = require_cuda_toolchain()
    module, source = tmp_path / "cells.f90", tmp_path / "main.f90"
    module.write_text(MODULE)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("cells::smooth",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["rejected"],
    ) == (1, [])
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert outputs[0].stdout == outputs[1].stdout
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in outputs[0].stderr.splitlines()
        )
        == 1
    )
