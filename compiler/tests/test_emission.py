"""Validate Entry emission, CLI output and native compilation."""

import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.driver.kernel_entry import emit_entry
from compiler.driver.options import CompilerOptions
from compiler.offload.config import OffloadConfig
from compiler.tests.cli_support import run_compiler
from compiler.tests.native_support import compile_cuda
from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.source_paths import NATIVE

FILL = NATIVE / "fill_array.f90"


def test_emitted_entry_describes_files_written_without_runtime(
    tmp_path: Path,
) -> None:
    emitted = emit_entry(
        FILL,
        "fill_array_module::fill_array",
        tmp_path / "out" / ".." / "entry",
        options=CompilerOptions(),
        offload_config=OffloadConfig(),
        common_header="runtime.hpp",
        runtime=False,
    )

    assert emitted.directory == tmp_path / "entry"
    assert emitted.compiled.function.name == "fill_array"
    assert len(emitted.compiled.plan.regions) == 1
    assert emitted.report["parallel_regions"] == 1
    assert emitted.report["outputs"] == [
        "runtime.hpp",
        "shared_entry.cu",
        "shared_interface.f90",
    ]
    assert list(emitted.outputs) == emitted.report["outputs"]
    assert emitted.outputs == {
        path.name: path.read_text() for path in emitted.directory.iterdir()
    }


def test_generated_cuda_does_not_depend_on_folder_of_source(
    tmp_path: Path,
) -> None:
    # An inlined Helper gives its loop a location in two files.
    rows = dedent("""\
        module rows
        contains
        subroutine fill_row(a, j, step)
        real, intent(inout) :: a(:, :)
        integer, intent(in) :: j, step
        integer :: i
        do i = 1, size(a, 1), step
          a(i, j) = i + j
        end do
        end subroutine
        end module
        """)
    field = dedent("""\
        module field
        use rows
        contains
        subroutine fill(a, step)
        real, intent(inout) :: a(:, :)
        integer, intent(in) :: step
        integer :: j
        do j = 1, size(a, 2), step
          call fill_row(a, j, step)
        end do
        end subroutine
        end module
        """)
    prepared = []
    for name in ("one", "other"):
        project, _ = prepare_sources(
            tmp_path / name,
            {"rows.f90": rows, "field.f90": field},
            ("field::fill",),
        )
        (entry,) = project["entries"]
        prepared.append((Path(entry) / "shared_entry.cu").read_text())

    assert "DO stride must be nonzero" in prepared[0]
    assert prepared[0] == prepared[1]


def _compile_fortran_runtime(executable: str, output: Path) -> None:
    result = subprocess.run(
        [executable, "-c", "fort_scoped_memory.f90", "-o", "runtime.o"],
        cwd=output,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.native
@pytest.mark.parametrize(
    "compiler", [pytest.param("nvcc", marks=pytest.mark.cuda)]
)
def test_custom_common_header_compiles(compiler: str, tmp_path: Path) -> None:
    executable = shutil.which(compiler)
    if executable is None:
        pytest.skip(
            f"Native capability unavailable: {compiler} is not installed"
        )
    generation = run_compiler(
        "--input",
        FILL,
        "--kernel",
        "fill_array",
        "--output-dir",
        tmp_path,
        "--common-header",
        "custom_support.cuh",
        timeout=30,
    )
    assert generation.returncode == 0, generation.stdout + generation.stderr
    assert (tmp_path / "custom_support.cuh").is_file()
    assert not (tmp_path / "common_functions.cuh").exists()
    compile_cuda(
        [executable],
        tmp_path / "shared_entry.cu",
        tmp_path / "generated.o",
        "-std=c++17",
        base=tmp_path,
    )


def _write_entry_source(name: str) -> str:
    return dedent(f"""\
        ! kernels
        module emission_names
          implicit none
          integer, parameter :: element_kind = kind(1.0d0)
        contains
          ! kernel
          subroutine {name}(arr, fort_internal_bridge, fort_internal_c_integer)
            real(element_kind), contiguous, intent(out) :: arr(:)
            integer, intent(in) :: fort_internal_bridge
            real(element_kind), intent(in) :: fort_internal_c_integer
            integer :: i
            do i = 1, fort_internal_bridge
              arr(i) = fort_internal_c_integer
            end do
          end subroutine {name}
        end module emission_names
        """)


def _generate_entry(
    name: str, tmp_path: Path
) -> tuple[subprocess.CompletedProcess[str], Path]:
    source = tmp_path / "input.f90"
    source.write_text(_write_entry_source(name))
    output = tmp_path / "generated"
    result = run_compiler(
        "--input", source, "--kernel", name, "--output-dir", output, timeout=30
    )
    return result, output


@pytest.mark.native
@pytest.mark.parametrize(
    "entry",
    [
        "c_int",
        "c_double",
        "c_float",
        "c_size_t",
        "start_hot",
        "finish_hot",
        "knd",
    ],
)
def test_iso_kind_entry_names_compile(entry: str, tmp_path: Path) -> None:
    executable = shutil.which("gfortran")
    if executable is None:
        pytest.skip("Native capability unavailable: gfortran is not installed")
    generation, output = _generate_entry(entry, tmp_path)
    assert generation.returncode == 0, generation.stdout + generation.stderr
    _compile_fortran_runtime(executable, output)
    compilation = subprocess.run(
        [executable, "-c", "shared_interface.f90", "-o", "generated.o"],
        cwd=output,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert compilation.returncode == 0, compilation.stdout + compilation.stderr


@pytest.mark.parametrize("entry", ["start_hot", "finish_hot", "knd"])
def test_removed_session_names_do_not_conflict_with_shared_entries(
    entry: str, tmp_path: Path
) -> None:
    generation, output = _generate_entry(entry, tmp_path)
    assert generation.returncode == 0, generation.stdout + generation.stderr
    assert (output / "shared_interface.f90").is_file()
    assert not (output / "generated_interface.f90").exists()


_TYPED_ARRAY_SOURCE = dedent("""\
    ! kernels
    module typed_arrays
      implicit none
      integer, parameter :: knd = kind(1.0d0)
    contains
      ! kernel
      subroutine typed_fill(indices, values, factor)
        integer, intent(out) :: indices(:,:,:,:)
        real, intent(out) :: values(:,:,:,:)
        real, intent(in) :: factor
        integer :: i,j,k,l
        do l = 1, size(indices, 4)
          do k = 1, size(indices, 3)
            do j = 1, size(indices, 2)
              do i = 1, size(indices, 1)
                indices(i,j,k,l) = i + 10*j + 100*k + 1000*l
                values(i,j,k,l) = factor + 0.25*i
              end do
            end do
          end do
        end do
      end subroutine typed_fill
    end module typed_arrays
    """)


@pytest.mark.native
@pytest.mark.parametrize(
    "compiler", ["gfortran", pytest.param("nvcc", marks=pytest.mark.cuda)]
)
def test_generic_array_abi_compiles(compiler: str, tmp_path: Path) -> None:
    executable = shutil.which(compiler)
    if executable is None:
        pytest.skip(
            f"Native capability unavailable: {compiler} is not installed"
        )
    source = tmp_path / "typed_arrays.f90"
    source.write_text(_TYPED_ARRAY_SOURCE)
    output = tmp_path / "generated"
    generation = run_compiler(
        "--input",
        source,
        "--kernel",
        "typed_fill",
        "--output-dir",
        output,
        timeout=30,
    )
    assert generation.returncode == 0, generation.stdout + generation.stderr
    if compiler == "gfortran":
        _compile_fortran_runtime(executable, output)
        compilation = subprocess.run(
            [executable, "-c", "shared_interface.f90", "-o", "generated.o"],
            cwd=output,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert compilation.returncode == 0, (
            compilation.stdout + compilation.stderr
        )
    else:
        compile_cuda(
            [executable],
            output / "shared_entry.cu",
            output / "generated.o",
            "-std=c++17",
            base=output,
        )


@pytest.mark.native
def test_maximum_fortran_rank_with_long_public_name_compiles(
    tmp_path: Path,
) -> None:
    executable = shutil.which("gfortran")
    if executable is None:
        pytest.skip("Native capability unavailable: gfortran is not installed")
    name = "array_" + "q" * 57
    shape = ",".join(":" for _ in range(15))
    indices = ",".join(["i", *("1" for _ in range(14))])
    source = tmp_path / "long_rank.f90"
    source.write_text(
        dedent(f"""\
            ! kernels
            module long_rank
            contains
              ! kernel
              subroutine rank_fifteen( &
                  {name})
                integer, intent(out) :: &
                  {name}({shape})
                integer :: i
                do i = 1, size({name}, 1)
                  {name}({indices}) = i
                end do
              end subroutine rank_fifteen
            end module long_rank
            """)
    )
    output = tmp_path / "generated"
    generation = run_compiler(
        "--input",
        source,
        "--kernel",
        "rank_fifteen",
        "--output-dir",
        output,
        timeout=30,
    )
    assert generation.returncode == 0, generation.stdout + generation.stderr
    _compile_fortran_runtime(executable, output)
    compilation = subprocess.run(
        [executable, "-c", "shared_interface.f90", "-o", "generated.o"],
        cwd=output,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert compilation.returncode == 0, compilation.stdout + compilation.stderr
