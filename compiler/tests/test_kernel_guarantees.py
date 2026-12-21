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

import pytest

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission.cuda.kernels import generate_kernel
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


def read_parameters(cuda: str, function: str) -> list[str]:
    """Read the parameters of a generated function, as declared."""
    declaration = re.search(
        rf"[ )]{function}\(\n(.*?)\n\) {{", cuda, flags=re.DOTALL
    )
    assert declaration, function
    return [
        line.strip().rstrip(",") for line in declaration.group(1).splitlines()
    ]


def read_array_parameter(cuda: str, function: str, array: str) -> str:
    """Read the type of the parameter that takes an array, by its name."""
    (parameter,) = [
        parameter
        for parameter in read_parameters(cuda, function)
        if re.search(rf"_{array}$", parameter)
    ]
    return parameter.rsplit(" ", 1)[0]


def read_member_types(cuda: str, group: str, member: int) -> list[str]:
    """Read the types of a merged kernel's parameters for one member."""
    return [
        parameter.rsplit(" ", 1)[0]
        for parameter in read_parameters(cuda, group)
        if parameter.split(" ")[-1].startswith(f"fort_member{member}_")
    ]


def read_points_types(cuda: str, region: int) -> list[str]:
    """
    Read the types of the parameters of a member's device function that the
    merged kernel passes.
    """
    return [
        parameter.rsplit(" ", 1)[0]
        for parameter in read_parameters(
            cuda, f"kernel_region_{region}_points"
        )[:-2]
    ]


READ_ONLY = "const double* __restrict__"
WRITABLE = "double* __restrict__"


def test_region_that_only_reads_array_takes_const_pointer():
    cuda = emit(*prepare(EXAMPLE))

    # Region 0 reads u, which region 2 writes.
    for function in ("kernel_region_0_device", "kernel_region_0_points"):
        assert read_array_parameter(cuda, function, "u") == READ_ONLY
        assert read_array_parameter(cuda, function, "v") == WRITABLE
    assert read_array_parameter(cuda, "kernel_region_2_device", "u") == (
        WRITABLE
    )
    for member in (0, 1):
        assert read_member_types(
            cuda, "kernel_group_0_1_device", member
        ) == read_points_types(cuda, member)

    # The host worker keeps its signature.
    assert f"static void cpu_0({WRITABLE} fort_v0_u," in cuda


def test_intent_in_array_stays_const_everywhere():
    cuda = emit(*prepare(EXAMPLE))
    for function in (
        "kernel_region_0_device",
        "kernel_region_1_device",
        "kernel_region_0_points",
        "kernel_region_1_points",
    ):
        assert read_array_parameter(cuda, function, "x") == READ_ONLY
    assert read_member_types(cuda, "kernel_group_0_1_device", 1)[0] == (
        READ_ONLY
    )
    for worker in ("cpu_0", "cpu_1", "cpu_2"):
        assert re.search(
            rf"static void {worker}\(.*{re.escape(READ_ONLY)} fort_v1_x,", cuda
        ), worker


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        pytest.param(
            dedent("""\
                do i = 1, n
                  v(i) = u(i)
                end do"""),
            READ_ONLY,
            id="read",
        ),
        pytest.param(
            dedent("""\
                do i = 1, n
                  v(i) = u(i)
                  if (x(i) > 0d0) u(i) = x(i)
                end do"""),
            WRITABLE,
            id="guarded-write",
        ),
        pytest.param(
            dedent("""\
                do i = 1, n
                  do j = 1, 3
                    v(i) = v(i) + u(j)
                  end do
                end do"""),
            READ_ONLY,
            id="sequential-read",
        ),
        pytest.param(
            dedent("""\
                do i = 1, n
                  do j = 1, 3
                    u(i) = u(i) + x(j)
                  end do
                end do"""),
            WRITABLE,
            id="sequential-write",
        ),
    ],
)
def test_pointer_is_const_only_where_region_cannot_write(body, pointer):
    cuda = emit(*prepare(body, DECLARATIONS + "\ninteger :: j"))
    assert read_array_parameter(cuda, "kernel_region_0_device", "u") == pointer


def test_copy_back_keeps_pointer_writable():
    source = dedent("""\
        module ex
        contains
        pure subroutine bump(a)
        real(8), intent(inout) :: a
        a = a + 1d0
        end subroutine
        subroutine three(u, v, n)
        real(8), intent(inout) :: u(:)
        real(8), intent(out) :: v(:)
        integer, intent(in) :: n
        integer :: i
        do i = 1, n
        v(i) = u(i)
        call bump(u(i))
        end do
        end subroutine
        end module
        """)
    with TemporaryDirectory() as directory:
        path = Path(directory, "ex.f90")
        path.write_text(source)
        function, plan = prepare_function(
            lower_file(path, "three"), options=CompilerOptions()
        )
    cuda = emit(function, plan)
    assert read_array_parameter(cuda, "kernel_region_0_device", "u") == (
        WRITABLE
    )


def test_array_written_in_kernel_stays_writable_without_listed_write():
    function, plan = prepare(EXAMPLE)
    region = plan.regions[2]
    unlisted = replace(region, write_symbols=())
    kernel = "\n".join(generate_kernel(unlisted))
    assert read_array_parameter(kernel, "kernel_region_2_device", "u") == (
        WRITABLE
    )
