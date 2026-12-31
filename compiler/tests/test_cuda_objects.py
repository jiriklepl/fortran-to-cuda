"""
Compiled CUDA objects that builds share through ccache: a later build compiles
again only what changed.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import (
    CUDA_LAUNCHER,
    Library,
    Toolchain,
    configure_and_compile,
    make_cuda_launcher,
    write_cmake_lists,
)
from compiler.tests.native_support import require_cxx
from compiler.tests.resident_application_support import require_fortran

pytestmark = pytest.mark.cuda


class Counts(NamedTuple):
    """What ccache did with the CUDA sources so far."""

    compiled: int
    reused: int


@pytest.fixture(autouse=True, name="objects")
def set_objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the objects of this test in a folder of its own."""
    if not shutil.which("ccache"):
        pytest.skip("ccache is required")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache/ftc/cuda-objects"


class Compilers(NamedTuple):
    """Compilers of the test's own, which a test can replace."""

    nvcc: Path
    host: Path


@pytest.fixture(name="compilers")
def write_compilers(tmp_path: Path) -> Compilers:
    """
    Write scripts that run nvcc and its host compiler.

    While there is a file ``hang`` beside them, nvcc writes part of an object
    and then waits for a minute.
    """
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("CUDA toolkit required")

    tools = tmp_path / "tools"
    tools.mkdir()
    compilers = Compilers(tools / "nvcc", tools / "g++")

    # ccache also runs `nvcc -E ... -c`, before it compiles.
    compilers.nvcc.write_text(
        dedent(f"""\
            #!/bin/sh
            case "$*" in
              *" -E "*) ;;
              *" -c "*) if [ -e {tools}/hang ]; then
                   echo part > scale.o; touch {tools}/started; sleep 60
                 fi ;;
            esac
            exec {nvcc} "$@"
            """)
    )
    compilers.host.write_text(f'#!/bin/sh\nexec {require_cxx()} "$@"\n')
    for path in compilers:
        path.chmod(0o755)
    return compilers


def read_counts(objects: Path) -> Counts:
    """Read ccache's counters of compiled and reused objects."""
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


def write_command(
    compilers: Compilers, source: Path, *options: str
) -> list[str | Path]:
    """Write the command that compiles a source, as CMake writes it."""
    directory = source.parent
    return [
        *make_cuda_launcher(directory, compilers),
        compilers.nvcc,
        f"-ccbin={compilers.host}",
        *options,
        *("-I", directory / "headers"),
        *("-c", source, "-o", directory / "scale.o"),
    ]


def compile_source(compilers: Compilers, source: Path, *options: str) -> bytes:
    """Compile a source and return the object."""
    directory = source.parent
    subprocess.run(
        write_command(compilers, source, *options), cwd=directory, check=True
    )
    return (directory / "scale.o").read_bytes()


def test_other_folder_reuses_object(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    first = compile_source(compilers, write_source(tmp_path / "one"))
    second = compile_source(compilers, write_source(tmp_path / "deeper/other"))
    assert read_counts(objects) == Counts(compiled=1, reused=1)
    assert first == second


def change_header(source: Path, compilers: Compilers) -> list[str]:
    (source.parent / "headers/scale.hpp").write_text("#define SCALE 3\n")
    return []


def change_source(source: Path, compilers: Compilers) -> list[str]:
    source.write_text(source.read_text().replace("*=", "+="))
    return []


def change_option(source: Path, compilers: Compilers) -> list[str]:
    return ["--fmad=false"]


def change_definition(source: Path, compilers: Compilers) -> list[str]:
    return ["-DSCALE=4"]


def change_nvcc(source: Path, compilers: Compilers) -> list[str]:
    upgrade(compilers.nvcc)
    return []


def change_host_compiler(source: Path, compilers: Compilers) -> list[str]:
    upgrade(compilers.host)
    return []


def upgrade(compiler: Path) -> None:
    """Change what a compiler prints as its version, and nothing else."""
    status = compiler.stat()
    text = compiler.read_text()
    shebang, body = text.split("\n", 1)
    version = '[ "$*" != --version ] || {{ echo {}; exit; }}\n'
    compiler.write_text(shebang + "\n" + version.format("9") + body)
    os.utime(compiler, ns=(status.st_atime_ns, status.st_mtime_ns))


@pytest.mark.parametrize(
    "change",
    [
        change_header,
        change_source,
        change_option,
        change_definition,
        change_nvcc,
        change_host_compiler,
    ],
)
def test_change_compiles_again(
    change: Callable[[Path, Compilers], list[str]],
    tmp_path: Path,
    objects: Path,
    compilers: Compilers,
):
    source = write_source(tmp_path / "work")
    compile_source(compilers, source)
    options = change(source, compilers)
    compile_source(compilers, source, *options)
    assert read_counts(objects) == Counts(compiled=2, reused=0)


def test_builds_at_once_keep_whole_object(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    sources = [write_source(tmp_path / f"build-{n}") for n in range(3)]
    with ThreadPoolExecutor() as pool:
        compiled = list(
            pool.map(lambda source: compile_source(compilers, source), sources)
        )
    assert sum(read_counts(objects)) == 3

    # What a later build gets is an object that nvcc wrote for one of them.
    later = compile_source(compilers, write_source(tmp_path / "later"))
    assert later in compiled


def test_interrupted_compile_leaves_no_object(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    source = write_source(tmp_path / "work")
    started = compilers.nvcc.parent / "started"
    (compilers.nvcc.parent / "hang").touch()
    compiling = subprocess.Popen(
        write_command(compilers, source),
        cwd=source.parent,
        start_new_session=True,
    )
    while not started.exists():
        assert compiling.poll() is None
        time.sleep(0.05)
    os.killpg(compiling.pid, signal.SIGKILL)
    compiling.wait()

    (compilers.nvcc.parent / "hang").unlink()
    after = compile_source(compilers, source)
    assert read_counts(objects) == Counts(compiled=1, reused=0)
    assert after == compile_source(compilers, write_source(tmp_path / "other"))


def test_ccache_reads_settings(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    launcher = make_cuda_launcher(tmp_path, compilers)
    printed = subprocess.run(
        [*launcher, "--show-config"], capture_output=True, text=True, check=True
    ).stdout
    settings = dict(
        line.removeprefix("(environment) ").split(" = ", 1)
        for line in printed.splitlines()
        if line.startswith("(environment) ")
    )
    assert settings["cache_dir"] == str(objects)
    assert settings["max_size"] == "1.0 GB"
    assert settings["base_dir"] == str(tmp_path)
    assert settings["hash_dir"] == "false"


def build_library(
    directory: Path, compilers: Compilers, checks_from: Path | None = None
) -> Path:
    """
    Build a library of one CUDA source with CMake.

    Return the build directory, from which another build can start.
    """
    text = write_cmake_lists(
        "scaling",
        [Library("scaling", (write_source(directory / "sources"),))],
        [],
        include_directories=(directory / "sources/headers",),
    )
    (directory / "CMakeLists.txt").write_text(text)
    return configure_and_compile(
        directory,
        checks_from=checks_from,
        toolchain=Toolchain.resolve(
            fortran=require_fortran(),
            cxx=str(compilers.host),
            nvcc=str(compilers.nvcc),
            architecture="86",
        ),
        keep_objects=True,
    )


def test_cmake_build_in_other_folder_reuses_object(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    build_library(tmp_path / "one", compilers)
    first = read_counts(objects)
    build_library(tmp_path / "deeper/other", compilers)
    second = read_counts(objects)
    assert second == Counts(first.compiled, first.reused + 1)


def test_cmake_build_with_other_host_compiler_compiles_again(
    tmp_path: Path, objects: Path, compilers: Compilers
):
    build_library(tmp_path / "one", compilers)
    first = read_counts(objects)
    upgrade(compilers.host)
    build_library(tmp_path / "other", compilers)
    assert read_counts(objects) == Counts(first.compiled + 1, first.reused)


def test_build_forgets_launcher_of_build_it_starts_from(
    tmp_path: Path,
    objects: Path,
    compilers: Compilers,
    monkeypatch: pytest.MonkeyPatch,
):
    first = build_library(tmp_path / "one", compilers)
    kept = read_counts(objects)

    # ccache cannot be used any more.
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "file"))
    build_library(tmp_path / "other", compilers, checks_from=first)
    assert read_counts(objects) == kept

    # The user has a launcher.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    launcher = tmp_path / "launcher"
    launcher.write_text(f'#!/bin/sh\ntouch {tmp_path}/ran\nexec "$@"\n')
    launcher.chmod(0o755)
    monkeypatch.setenv(CUDA_LAUNCHER, str(launcher))
    build_library(tmp_path / "third", compilers, checks_from=first)
    assert (tmp_path / "ran").exists()
    assert read_counts(objects) == kept


@pytest.mark.parametrize("folder", ["file", "a;b", "a$b"])
def test_folder_that_cannot_be_used_runs_nvcc_alone(
    folder: str,
    tmp_path: Path,
    compilers: Compilers,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / folder))
    assert make_cuda_launcher(tmp_path, compilers) == []


def test_missing_ccache_runs_nvcc_alone(
    tmp_path: Path, compilers: Compilers, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert make_cuda_launcher(tmp_path, compilers) == []
