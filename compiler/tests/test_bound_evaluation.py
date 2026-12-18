"""
An entry evaluates the bounds of a loop only where the source does, also where
its region runs the loops of a nest in another order.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.driver.kernel_entry import compile_entry, emit_entry
from compiler.driver.options import CompilerOptions
from compiler.emission.common.resources import read_scoped_runtime
from compiler.emission.numerical_contract import list_cuda_compile_options
from compiler.offload.config import OffloadConfig
from compiler.tests.ir_support import narrow

# In each nest the loop over `i` cannot run in parallel and the one over `j`
# can: the region runs `j` in parallel and `i` as a sequential loop inside it.
# The source evaluates `4/n` only where the loop over `i` has an iteration.
# `twice` has two such nests of one domain, which fusion at level 1 could join.
SOURCE = dedent("""\
    module bounds
    implicit none
    contains
    subroutine ascending(a, n)
      integer, intent(inout) :: a(:)
      integer, intent(in) :: n
      integer :: i, j
      do i = 1, n
        do j = 1, 4/n
          a(j) = a(j) + i
        end do
      end do
    end subroutine
    subroutine descending(a, n)
      integer, intent(inout) :: a(:)
      integer, intent(in) :: n
      integer :: i, j
      do i = n, 1, -1
        do j = 1, 4/n
          a(j) = a(j) + i
        end do
      end do
    end subroutine
    subroutine twice(a, n)
      integer, intent(inout) :: a(:)
      integer, intent(in) :: n
      integer :: i, j
      do i = 1, n
        do j = 1, 4/n
          a(j) = a(j) + i
        end do
      end do
      do i = 1, n
        do j = 1, 4/n
          a(j) = a(j) + i
        end do
      end do
    end subroutine
    end module
    """)

# What each routine of `SOURCE` leaves in both elements of an array of zeros
# where `n` is 2.
EXPECTED_WHERE_N_IS_2 = {"ascending": 3, "descending": 3, "twice": 6}

# A program that calls an entry on an array of two zeros and prints the array.
# Its two arguments are the mode of the call, 0 for the host or 1 for the GPU,
# and `n`.
DRIVER = dedent("""\
    program driver
      use iso_c_binding
      use fort_scoped_memory
      use {module}, only: run
      implicit none
      integer(c_int), target :: a(2) = 0
      integer(c_size_t), target :: extents(1) = 2
      integer(c_int64_t), target :: lower_bounds(1) = 1
      integer(c_int64_t) :: context, handle
      integer(c_int) :: mode, n
      character(8) :: argument
      call get_command_argument(1, argument)
      read(argument, *) mode
      call get_command_argument(2, argument)
      read(argument, *) n
      call check(fort_scope_create(0_c_int, context))
      call check(fort_scope_register(context, 1_c_int64_t, 1_c_int64_t, &
        fort_scope_layout(rank=1, element_type=FORT_SCOPE_INTEGER32, &
          element_bytes=4_c_size_t, host=c_loc(a), extents=c_loc(extents), &
          lower_bounds=c_loc(lower_bounds), generation=1_c_int64_t), &
        1_c_int, handle))
      call check(run(context, mode, handle, n))
      call check(fort_scope_wait(context))
      call check(fort_scope_close(context))
      print '(2i3)', a
    contains
      subroutine check(status)
        integer(c_int), intent(in) :: status
        if (status /= FORT_SCOPE_OK) error stop 'runtime status'
      end subroutine
    end program
    """)


def _run(command: list[str], directory: Path) -> None:
    """Run a command in the directory, and check that it succeeds."""
    result = subprocess.run(
        command,
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _compile_cuda(
    nvcc: list[str], source: str, target: str, directory: Path, runtime: Path
) -> None:
    """Compile a CUDA source of the directory against the runtime's headers."""
    _run(
        [
            *nvcc,
            "-std=c++17",
            "-arch=" + os.environ.get("FORT_TEST_CUDA_ARCH", "native"),
            *list_cuda_compile_options(),
            "-I",
            str(runtime),
            "-c",
            source,
            "-o",
            target,
        ],
        directory,
    )


@pytest.fixture(scope="module")
def nvcc() -> list[str]:
    """
    Give the command that compiles and links CUDA, with every undefined
    behaviour of host code fatal.

    Its host compiler is g++-14, or g++ where there is none. Skips the tests
    that build where nvcc, a host compiler or gfortran is missing.
    """
    executable = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not (executable and host and shutil.which("gfortran")):
        pytest.skip("nvcc, g++ and gfortran are required")

    return [
        executable,
        "-ccbin",
        host,
        "-Xcompiler=-fopenmp,-fsanitize=undefined,-fno-sanitize-recover=all",
    ]


@pytest.fixture(scope="module")
def runtime(tmp_path_factory: pytest.TempPathFactory, nvcc: list[str]) -> Path:
    """
    Build the scoped runtime that every entry calls.

    Returns its directory, which holds its sources, its objects and the module
    of its Fortran interface.
    """
    directory = tmp_path_factory.mktemp("bounds") / "runtime"
    directory.mkdir()
    sources, _manifest = read_scoped_runtime()
    for name, text in sources.items():
        (directory / name).write_text(text)
    _compile_cuda(nvcc, "scoped_runtime.cu", "runtime.o", directory, directory)
    _run(["gfortran", "-c", "fort_scoped_memory.f90"], directory)
    return directory


@pytest.fixture(scope="module", params=list(EXPECTED_WHERE_N_IS_2))
def entry(request: pytest.FixtureRequest) -> str:
    """Name a routine of `SOURCE`."""
    return request.param


@pytest.fixture(scope="module", params=[0, 1], ids=lambda level: f"opt{level}")
def level(request: pytest.FixtureRequest) -> int:
    """Give an optimization level to compile the routine at."""
    return request.param


@pytest.fixture(scope="module")
def program(entry: str, level: int, runtime: Path, nvcc: list[str]) -> Path:
    """Build a program that calls the entry, compiled at the level."""
    directory = runtime.parent / f"{entry}-{level}"
    directory.mkdir()
    source = directory / "bounds.f90"
    source.write_text(SOURCE)
    report = emit_entry(
        source,
        entry,
        directory,
        options=CompilerOptions(opt_level=level),
        offload_config=OffloadConfig(),
        common_header="common_functions.cuh",
        runtime=False,
    )
    (directory / "driver.f90").write_text(
        DRIVER.format(module=narrow(report["scoped"], dict)["fortran_module"])
    )

    _compile_cuda(nvcc, "shared_entry.cu", "entry.o", directory, runtime)
    _run(["gfortran", "-c", "shared_interface.f90"], directory)
    _run(["gfortran", "-I", str(runtime), "-c", "driver.f90"], directory)
    _run(
        [
            *nvcc,
            "driver.o",
            "shared_interface.o",
            "entry.o",
            str(runtime / "fort_scoped_memory.o"),
            str(runtime / "runtime.o"),
            "-lgfortran",
            "-o",
            "driver",
        ],
        directory,
    )
    return directory / "driver"


@pytest.mark.cuda
@pytest.mark.parametrize("n", [0, 2])
@pytest.mark.parametrize("mode", [0, 1], ids=["host", "gpu"])
def test_the_bound_of_an_inner_loop_is_evaluated_only_where_the_source_reaches_it(
    entry: str, program: Path, mode: int, n: int
) -> None:
    result = subprocess.run(
        [str(program), str(mode), str(n)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    expected = EXPECTED_WHERE_N_IS_2[entry] if n == 2 else 0
    assert result.stdout.split() == [str(expected), str(expected)]


def test_an_entry_guards_the_bound_of_an_inner_loop_by_the_extent_of_the_outer(
    entry: str, level: int, tmp_path: Path
) -> None:
    source = tmp_path / "bounds.f90"
    source.write_text(SOURCE)
    compiled = compile_entry(
        source,
        entry,
        options=CompilerOptions(opt_level=level),
        offload_config=OffloadConfig(),
    )

    # Every evaluation of `4/n` is that of the upper bound of the region's axis
    # 0, the loop over `j`, where the first loop of the source's nest has an
    # iteration.
    assert {
        line.strip()
        for line in compiled.sources.artifacts["shared_entry.cu"].splitlines()
        if "4 / fort_v1_n" in line
    } == {
        "const int fort_internal_upper0 = "
        "(fort_internal_extent_outer0 > 0) ? ((4 / fort_v1_n)) : 0;"
    }
