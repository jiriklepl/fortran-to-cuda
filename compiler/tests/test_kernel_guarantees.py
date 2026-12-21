"""
What the compiler knows of a Parallel region reaches its CUDA kernels: launch
bounds that match the schedule, pointers to const data for arrays the region
only reads, and loop values fixed at compile time.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission.cuda.scoped import generate_scoped
from compiler.frontend import lower_file
from compiler.ir import ExecutionPlan, FunctionIR, RegionSchedule
from compiler.offload.config import OffloadConfig
from compiler.tests.ir_support import narrow

# Region 0 reads u and region 2 writes it; regions 0 and 1 share a launch.
EXAMPLE = dedent("""\
    do i = 1, n
      v(i) = u(i) + x(i)
    end do
    do i = 1, n - 1
      w(i) = x(i)
    end do
    do i = 1, n - 2
      u(i) = 2d0 * u(i)
    end do""")

DECLARATIONS = dedent("""\
    real(8), intent(inout) :: u(:)
    real(8), intent(in) :: x(:)
    real(8), intent(out) :: v(:), w(:)""")


def prepare(
    body: str, declarations: str = DECLARATIONS
) -> tuple[FunctionIR, ExecutionPlan]:
    source = dedent("""\
        module ex
        contains
        subroutine three(u, x, v, w, n)
        {declarations}
        integer, intent(in) :: n
        integer :: i
        {body}
        end subroutine
        end module
        """).format(declarations=declarations, body=body)
    with TemporaryDirectory() as directory:
        path = Path(directory, "ex.f90")
        path.write_text(source)
        return prepare_function(
            lower_file(path, "three"), options=CompilerOptions()
        )


def emit(function: FunctionIR, plan: ExecutionPlan) -> str:
    return generate_scoped(
        function, plan, OffloadConfig(), "common_functions.cuh"
    ).cuda


def read_scheduled_threads(plan: ExecutionPlan) -> set[int]:
    return {
        narrow(region.schedule, RegionSchedule).cuda_threads
        for region in plan.regions
    }


def read_launch_bounds(cuda: str) -> dict[str, int]:
    """Read the launch bound of every kernel, by the kernel's name."""
    kernels = re.findall(
        r"__global__ void (?:__launch_bounds__\((\d+)\) )?(\w+)\(", cuda
    )
    assert all(bound for bound, _name in kernels), kernels
    return {name: int(bound) for bound, name in kernels}


def read_launch_sizes(cuda: str) -> list[int]:
    """Read the block size of every direct launch and queued descriptor."""
    return [
        int(size)
        for size in re.findall(
            r"constexpr unsigned int fort_internal_threads = (\d+);"
            r"|\.block\[0\] = (\d+);",
            cuda,
        )
        for size in size
        if size
    ]


def test_kernels_declare_launch_bounds_of_their_schedule():
    function, plan = prepare(EXAMPLE)
    (threads,) = read_scheduled_threads(plan)
    cuda = emit(function, plan)
    assert read_launch_bounds(cuda) == {
        "kernel_region_0_device": threads,
        "kernel_region_1_device": threads,
        "kernel_region_2_device": threads,
        "kernel_group_0_1_device": threads,
    }

    # Three direct launches, three queued tasks and the merged one.
    assert read_launch_sizes(cuda) == [threads] * 7


def test_launch_bounds_and_launches_follow_nondefault_size():
    function, plan = prepare(EXAMPLE)
    (default,) = read_scheduled_threads(plan)
    threads = default // 2
    plan = plan.map_regions(
        lambda region: (
            replace(
                region,
                schedule=replace(
                    narrow(region.schedule, RegionSchedule),
                    cuda_threads=threads,
                ),
            ),
            (),
        )
    )
    cuda = emit(function, plan)
    assert set(read_launch_bounds(cuda).values()) == {threads}
    assert read_launch_sizes(cuda) == [threads] * 7

    # Direct launches count blocks of fort_internal_threads, queued ones of
    # the size itself.
    divisors = re.findall(r"\(fort_\w+ - 1\) / (\w+) \+ 1", cuda)
    assert sorted(set(divisors)) == sorted(
        {"fort_internal_threads", str(threads)}
    )
    assert len(divisors) == 7


def test_regions_of_different_sizes_keep_their_own_launches():
    function, plan = prepare(EXAMPLE)
    (default,) = read_scheduled_threads(plan)
    sizes = {0: default, 1: default // 2, 2: default}
    plan = plan.map_regions(
        lambda region: (
            replace(
                region,
                schedule=replace(
                    narrow(region.schedule, RegionSchedule),
                    cuda_threads=sizes[region.id],
                ),
            ),
            (),
        )
    )
    cuda = emit(function, plan)
    assert read_launch_bounds(cuda) == {
        f"kernel_region_{region}_device": size for region, size in sizes.items()
    }
    assert "kernel_group_" not in cuda
