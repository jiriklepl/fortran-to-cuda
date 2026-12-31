"""
Compiled CUDA objects that builds share through ccache: a later build compiles
again only what changed.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import (
    Library,
    Toolchain,
    configure_and_compile,
    find_cuda_launcher,
    write_cmake_lists,
)
from compiler.tests.native_support import require_cxx
from compiler.tests.resident_application_support import require_fortran

pytestmark = pytest.mark.cuda


class Counts(NamedTuple):
    """What ccache did with the CUDA sources so far."""

    compiled: int
    reused: int


@pytest.fixture(autouse=True)
def objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the objects of this test in a folder of its own."""
    if not shutil.which("ccache"):
        pytest.skip("ccache is required")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache/ftc/cuda-objects"


@pytest.fixture
def nvcc(tmp_path: Path) -> Path:
    """Write an nvcc of the test's own, which a test can replace."""
    real = shutil.which("nvcc")
    if real is None:
        pytest.skip("CUDA toolkit required")
    tools = tmp_path / "tools"
    tools.mkdir()
    path = tools / "nvcc"
    path.write_text(f'#!/bin/sh\nexec {real} "$@"\n')
    path.chmod(0o755)
    return path


def count(objects: Path) -> Counts:
    printed = subprocess.run(
        ["ccache", "--dir", objects, "--print-stats"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    counters = dict(line.split("\t") for line in printed.splitlines())
    return Counts(
        int(counters["cache_miss"]),
        int(counters["direct_cache_hit"])
        + int(counters["preprocessed_cache_hit"]),
    )


def write_source(directory: Path) -> Path:
    """Write a CUDA source that includes a header from another folder."""
    (directory / "headers").mkdir(parents=True)
    (directory / "headers/scale.hpp").write_text(
        dedent("""\
            #ifndef SCALE
            #define SCALE 2
            #endif
            """)
    )
    source = directory / "scale.cu"
    source.write_text(
        dedent("""\
            #include "scale.hpp"
            __global__ void scale(double* a) {
                a[threadIdx.x] *= SCALE;
            }
            """)
    )
    return source


def compile_source(nvcc: Path, source: Path, *options: str) -> bytes:
    """Compile a source as a build does and return the object."""
    directory = source.parent
    subprocess.run(
        [
            *find_cuda_launcher(directory),
            nvcc,
            *("-ccbin", require_cxx()),
            *options,
            *("-I", directory / "headers"),
            *("-c", source, "-o", directory / "scale.o"),
        ],
        cwd=directory,
        check=True,
    )
    return (directory / "scale.o").read_bytes()


def test_other_folder_reuses_object(tmp_path: Path, objects: Path, nvcc: Path):
    first = compile_source(nvcc, write_source(tmp_path / "one"))
    second = compile_source(nvcc, write_source(tmp_path / "deeper/other"))
    assert count(objects) == Counts(compiled=1, reused=1)
    assert first == second


def change_header(source: Path, nvcc: Path) -> list[str]:
    (source.parent / "headers/scale.hpp").write_text("#define SCALE 3\n")
    return []


def change_source(source: Path, nvcc: Path) -> list[str]:
    source.write_text(source.read_text().replace("*=", "+="))
    return []


def change_option(source: Path, nvcc: Path) -> list[str]:
    return ["--fmad=false"]


def change_definition(source: Path, nvcc: Path) -> list[str]:
    return ["-DSCALE=4"]


def change_nvcc(source: Path, nvcc: Path) -> list[str]:
    # An upgrade in place, with another text and time of the program.
    nvcc.write_text(nvcc.read_text() + "# Another version.\n")
    return []


@pytest.mark.parametrize(
    "change",
    [
        change_header,
        change_source,
        change_option,
        change_definition,
        change_nvcc,
    ],
)
def test_change_compiles_again(
    change: Callable[[Path, Path], list[str]],
    tmp_path: Path,
    objects: Path,
    nvcc: Path,
):
    source = write_source(tmp_path / "work")
    compile_source(nvcc, source)
    options = change(source, nvcc)
    compile_source(nvcc, source, *options)
    assert count(objects) == Counts(compiled=2, reused=0)


def build_library(directory: Path, nvcc: Path) -> None:
    """Build a library of one CUDA source with CMake."""
    text = write_cmake_lists(
        "scaling",
        [Library("scaling", (write_source(directory / "sources"),))],
        [],
        include_directories=(directory / "sources/headers",),
    )
    (directory / "CMakeLists.txt").write_text(text)
    configure_and_compile(
        directory,
        toolchain=Toolchain.resolve(
            fortran=require_fortran(),
            cxx=require_cxx(),
            nvcc=str(nvcc),
            architecture="86",
        ),
        keep_objects=True,
    )


def test_cmake_build_in_other_folder_reuses_object(
    tmp_path: Path, objects: Path, nvcc: Path
):
    build_library(tmp_path / "one", nvcc)
    first = count(objects)
    build_library(tmp_path / "deeper/other", nvcc)
    second = count(objects)
    assert second == Counts(first.compiled, first.reused + 1)


def test_build_without_ccache_or_writable_folder_runs_nvcc_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert find_cuda_launcher(tmp_path) != []
    with monkeypatch.context() as context:
        (tmp_path / "file").write_text("")
        context.setenv("XDG_CACHE_HOME", str(tmp_path / "file"))
        assert find_cuda_launcher(tmp_path) == []

    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_cuda_launcher(tmp_path) == []
