"""
Two regions that write one array share a launch while their actual sections stay
apart.
Direct, queued, merged and fallback launches give the results of the native
build.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission import read_common_header
from compiler.emission.common.resources import read_scoped_runtime
from compiler.emission.cuda.scoped import generate_scoped
from compiler.frontend import lower_file
from compiler.offload.config import OffloadConfig
from compiler.tests.native_support import compile_cuda
from compiler.tests.resident_application_support import (
    build_programs,
    read_compiler_reports,
    run_program,
)
from compiler.tests.source_paths import LANGUAGE

# Whether [1,3] and [n-1,n] meet depends on n, so the compiler leaves it to the
# runtime.
SOURCE = LANGUAGE / "merged_launch_sections/original.f90"

DRIVER = LANGUAGE / "merged_launch_sections/driver.cu"


@pytest.mark.cuda
def test_runtime_decides_whether_sections_of_one_array_share_launch(
    tmp_path,
):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit and host C++ compiler required")
    function, plan = prepare_function(
        lower_file(SOURCE, "entry"), options=CompilerOptions()
    )
    generated = generate_scoped(
        function, plan, OffloadConfig(), "common_functions.cuh"
    )
    assert [
        group["regions"]
        for group in generated.report["graph_execution"]["groups"]
        if len(group["regions"]) > 1
    ] == [[0, 1]]
    artifacts, _manifest = read_scoped_runtime()
    for name, content in artifacts.items():
        (tmp_path / name).write_text(content)
    (tmp_path / "common_functions.cuh").write_text(read_common_header())
    (tmp_path / "entry.cu").write_text(generated.cuda)
    (tmp_path / "driver.cu").write_text(
        DRIVER.read_text().replace("ENTRY", generated.report["entry"])
    )
    target = tmp_path / "test"
    command = [nvcc, "-ccbin", host, "-Xcompiler=-fopenmp"]
    objects = []
    for name in ("entry", "scoped_runtime", "driver"):
        objects.append(tmp_path / f"{name}.o")
        compile_cuda(
            command,
            tmp_path / f"{name}.cu",
            objects[-1],
            "-std=c++17",
            "-Xcompiler=-ffp-contract=off",
            "--fmad=false",
            base=tmp_path,
        )
    subprocess.run([*command, *objects, "-o", target], check=True, timeout=300)
    result = subprocess.run(
        [str(target)], capture_output=True, text=True, timeout=60
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr


# Regions 0 and 1 share a launch where [1,3] and [k,n] stay apart.
# They run their own kernels where the sections meet.
# Region 2 reads u through a pointer to const data, and writes v under a
# condition.
# Region 3 reads a bound from u, which region 0 writes, so it is launched where
# it stands.
GUARANTEES = dedent("""\
    module faces
    contains
    subroutine update(u, v, w, x, n, k)
    real(8), intent(inout) :: u(:), v(:), w(:)
    real(8), intent(in) :: x(:)
    integer, intent(in) :: n, k
    integer :: i
    do i = 1, 3
    u(i) = x(i)
    end do
    do i = n, k, -1
    u(i) = 2d0 * x(i)
    end do
    do i = 1, n
    if (x(i) > 40d0) v(i) = v(i) + u(i)
    end do
    do i = 1, (n - k) * n + int(u(1))
    w(i) = 3d0 * x(i)
    end do
    end subroutine
    end module
    """)

# Each call changes the bounds.
# 300 points fill no whole number of blocks.
# The sections [1,3] and [3,4] meet.
# The last two calls leave regions with no work.
GUARANTEES_MAIN = dedent("""\
    program main
    use faces
    implicit none
    real(8) :: u(300), v(300), w(300), x(300)
    integer :: i, call
    integer, parameter :: ns(4) = [300, 4, 2, 0], ks(4) = [299, 3, 3, 1]
    do i = 1, 300
    x(i) = 0.5d0 * i
    end do
    u = -1d0
    v = 1d0
    w = 0d0
    do call = 1, 4
    !$fort enter
    call update(u, v, w, x, ns(call), ks(call))
    !$fort leave
    print '(*(es24.16e3))', sum(u), sum(v), sum(w), u(1:5), u(299:300), &
    v(299:300), w(299:300)
    end do
    !$fort close
    end program
    """)


def count_events_per_call(trace: list[str], kind: str) -> list[int]:
    """Count the events of each call, which ends where the host observes."""
    counts, events = [], 0
    for line in trace:
        if line.startswith(f"FORT_SCOPED {kind} "):
            events += 1
        elif line.startswith("FORT_SCOPED observe "):
            counts.append(events)
            events = 0
    return counts


@pytest.mark.cuda
def test_direct_queued_merged_and_fallback_launches_match_native(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"faces.f90": GUARANTEES},
        {"main": GUARANTEES_MAIN},
        ("faces::update",),
    )
    (report,) = read_compiler_reports(prepared)
    assert [
        group["regions"]
        for group in report["scoped"]["graph_execution"]["groups"]
        if len(group["regions"]) > 1
    ] == [[0, 1]]

    # Region 1 steps by a fixed -1, and the direct launch of region 3 runs a
    # kernel with a fixed lower bound and stride.
    (entry,) = prepared["entries"]
    cuda = Path(entry, "shared_entry.cu").read_text()
    for region, values in (
        (1, ("stride0 = -1",)),
        (3, ("lower0 = 1", "stride0 = 1")),
    ):
        kernel = cuda.split(f" kernel_region_{region}_device(", 1)[1]
        kernel = kernel.split("\n}\n", 1)[0]
        for value in values:
            assert f"constexpr int fort_internal_{value};" in kernel
    native = run_program(binaries["main-native"], cwd=tmp_path).output
    for queue in ("0", "1"):
        device = run_program(
            binaries["main"],
            cwd=tmp_path,
            FORT_SCOPE_GRAPH_QUEUE=queue,
            FORT_RUNTIME_TRACE="1",
        )
        assert device.output == native, queue

        # Call 1 queues regions 0 and 1 as one task.
        # Call 2 queues them one by one.
        # The last two calls leave regions 1 and 3 without work.
        # Region 3 runs its own launch without the queue.
        assert count_events_per_call(device.trace, "queue_enqueue") == [
            2,
            3,
            2,
            1,
        ], queue
        assert count_events_per_call(device.trace, "launch") == [
            3,
            4,
            2,
            1,
        ], queue
