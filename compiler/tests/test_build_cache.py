"""The **Build cache**: reused compiler checks and the **Runtime library**."""

import os
import threading
import time
from pathlib import Path
from textwrap import dedent
from typing import cast

import pytest

from compiler.resident import build as resident_build
from compiler.resident.build import (
    Toolchain,
    build_project,
    build_runtime_library,
    copy_compiler_checks,
    fill_cache_entry,
)
from compiler.resident.project import PreparedProject


def test_compiler_checks_come_without_entries_of_their_project(tmp_path):
    configured = tmp_path / "cache/toolchain-1/build"
    (configured / "CMakeFiles/4.4.5").mkdir(parents=True)
    (configured / "CMakeFiles/4.4.5/CMakeCUDACompiler.cmake").write_text(
        'set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")\n'
    )
    (configured / "CMakeFiles/rules.ninja").write_text("")
    (configured / "CMakeCache.txt").write_text(
        dedent(f"""\
        # This is the CMakeCache file.
        # For build in directory: {configured}

        //Path to a program.
        CMAKE_NM:FILEPATH=/usr/bin/nm

        //Value Computed by CMake
        CMAKE_PROJECT_NAME:STATIC=toolchain

        //Value Computed by CMake
        toolchain_IS_TOP_LEVEL:STATIC=ON

        //Directory under which to collect all populated package redirects
        //files
        CMAKE_FIND_PACKAGE_REDIRECTS_DIR:STATIC={configured}/CMakeFiles/pkg

        //CXX compiler flags for OpenMP parallelization
        OpenMP_CXX_FLAGS:STRING=-fopenmp
        """)
    )

    # CMake wrote the directories resolved; they are given through a link.
    (tmp_path / "link").symlink_to(tmp_path / "cache")
    output = tmp_path / "app/build"
    output.mkdir(parents=True)
    copy_compiler_checks(tmp_path / "link/toolchain-1/build", output)
    assert (output / "CMakeCache.txt").read_text() == dedent("""\
        # This is the CMakeCache file.

        //Path to a program.
        CMAKE_NM:FILEPATH=/usr/bin/nm




        //CXX compiler flags for OpenMP parallelization
        OpenMP_CXX_FLAGS:STRING=-fopenmp
        """)
    assert (output / "CMakeFiles/4.4.5/CMakeCUDACompiler.cmake").exists()
    assert not (output / "CMakeFiles/rules.ninja").exists()

    # A build configured before keeps its own checks.
    (output / "CMakeCache.txt").write_text("OWN:STRING=1\n")
    copy_compiler_checks(configured, output)
    assert (output / "CMakeCache.txt").read_text() == "OWN:STRING=1\n"


def test_cache_entry_is_filled_once_and_again_after_failure(tmp_path):
    fills = []

    def fail(entry):
        fills.append(entry)
        raise RuntimeError("compile failed")

    with pytest.raises(RuntimeError):
        fill_cache_entry(tmp_path, "key", fail)

    entry = fill_cache_entry(tmp_path, "key", fills.append)
    assert entry == tmp_path / "key"
    assert fill_cache_entry(tmp_path, "key", fills.append) == entry
    assert fills == [entry, entry]


def test_processes_asking_for_one_key_wait_for_one_fill(tmp_path):
    fills = []

    def fill(entry):
        fills.append(entry)

        # Long enough for the other thread to ask meanwhile.
        time.sleep(0.5)
        (entry / "library").write_text("")

    entries = []
    threads = [
        threading.Thread(
            target=lambda: entries.append(
                fill_cache_entry(tmp_path, "key", fill)
            )
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(fills) == 1
    assert entries == [tmp_path / "key"] * 2


@pytest.fixture
def fake_toolchain(tmp_path, monkeypatch):
    """
    Put stand-ins for CMake and the compilers on PATH; record each configure as
    its directory and the build its checks come from.
    """
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("cmake", "fc", "cxx", "nvcc"):
        (tools / name).write_text("#!/bin/sh\n")
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")

    configured = []
    monkeypatch.setattr(
        resident_build,
        "configure_and_compile",
        lambda directory, checks_from=None, **options: configured.append(
            (directory, checks_from)
        ),
    )
    return configured


def build_fake_runtime(
    directory,
    cache,
    *,
    fortran_options=("-O3",),
    definitions=(),
    strict_fp=True,
):
    """Build the runtime library with the stand-ins of `fake_toolchain`."""
    return build_runtime_library(
        directory,
        cache=cache,
        toolchain=Toolchain.resolve(
            fortran="fc", cxx="cxx", nvcc="nvcc", architecture="86"
        ),
        jobs=1,
        fortran_options=fortran_options,
        definitions=definitions,
        strict_fp=strict_fp,
    )


def test_runtime_library_is_compiled_once_per_key(tmp_path, fake_toolchain):
    # A cache given through a link is the directory the link leads to.
    (tmp_path / "cache").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "cache")
    cache = tmp_path / "link"
    first = build_fake_runtime(tmp_path / "a", cache)
    assert build_fake_runtime(tmp_path / "b", cache) == first
    assert first.checks_from.parent.parent == tmp_path / "cache"

    # The toolchain is configured first; the library's configure starts from it.
    [(toolchain, _), (library, checks_from)] = fake_toolchain
    assert toolchain.name.startswith("toolchain-")
    assert (library, checks_from) == (
        first.checks_from.parent,
        toolchain / "build",
    )

    # Each option the runtime is compiled with is part of the key.
    others = {
        library.checks_from
        for library in (
            build_fake_runtime(
                tmp_path / "c",
                cache,
                fortran_options=("-O3", "-fdefault-real-8"),
            ),
            build_fake_runtime(tmp_path / "c", cache, definitions=("DOUBLE",)),
            build_fake_runtime(tmp_path / "c", cache, strict_fp=False),
        )
    }
    assert len(others) == 3
    assert first.checks_from not in others

    # One toolchain serves every option.
    assert len(fake_toolchain) == 5
    assert {checks_from for _, checks_from in fake_toolchain[1:]} == {
        toolchain / "build"
    }

    # A changed compiler is a new toolchain and a new library.
    nvcc = tmp_path / "tools/nvcc"
    os.utime(nvcc, ns=(0, nvcc.stat().st_mtime_ns + 1))
    assert (
        build_fake_runtime(tmp_path / "d", cache).checks_from
        != first.checks_from
    )
    assert fake_toolchain[-2][0] != toolchain


@pytest.mark.parametrize("cached", [True, False])
def test_only_build_with_cache_keeps_objects(
    cached, tmp_path, monkeypatch, fake_toolchain
):
    kept = []

    def record(directory, *, keep_objects=False, **options):
        # The empty project of the toolchain has no CUDA source.
        if not directory.name.startswith("toolchain-"):
            kept.append(keep_objects)

    monkeypatch.setattr(resident_build, "configure_and_compile", record)
    build_project(
        tmp_path / "app",
        "app",
        [],
        [],
        toolchain=Toolchain.resolve(
            fortran="fc", cxx="cxx", nvcc="nvcc", architecture="86"
        ),
        jobs=1,
        cache=tmp_path / "cache" if cached else None,
        definitions=(),
        fortran_options=(),
        strict_fp=True,
        include_directories=(),
    )

    # The runtime library, then the application
    assert kept == [cached, cached]


def test_runtime_library_is_static_library_of_runtime_sources(
    tmp_path, fake_toolchain
):
    # Without a cache, it is configured from nothing in the build.
    library = build_fake_runtime(tmp_path / "app", None)
    directory = tmp_path / "app/runtime-library"
    assert fake_toolchain == [(directory, None)]
    assert library.checks_from == directory / "build"

    text = (directory / "CMakeLists.txt").read_text()
    assert "add_library(runtime_objects STATIC" in text
    assert f'"{directory / "runtime/scoped_runtime.cu"}"' in text
    assert "project(runtime LANGUAGES C CXX Fortran CUDA)" in text


def test_runtime_import_names_archive_and_modules(tmp_path, fake_toolchain):
    library = build_fake_runtime(tmp_path, None)
    assert library.target == "resident_runtime"
    assert library.checks_from == tmp_path / "runtime-library/build"
    assert "\n".join(library.prologue) == dedent(f"""\
        add_library(resident_runtime STATIC IMPORTED)
        set_target_properties(resident_runtime PROPERTIES
          IMPORTED_LOCATION "{tmp_path}/runtime-library/build/libruntime_objects.a"
          IMPORTED_LINK_INTERFACE_LANGUAGES "CXX;CUDA;Fortran"
          INTERFACE_INCLUDE_DIRECTORIES "$<$<COMPILE_LANGUAGE:Fortran>:{tmp_path}/runtime-library/build/runtime-modules>"
          INTERFACE_LINK_LIBRARIES "CUDA::cudart;OpenMP::OpenMP_Fortran"
        )""")


def test_resident_sources_leave_runtime_to_its_library(tmp_path):
    entry = tmp_path / "entries/e1"
    # Only what the listing reads.
    prepared = {
        "sources": [
            {"original": str(tmp_path / "m.f90"), "resident": "r/m.f90"},
            {"original": str(tmp_path / "main.f90"), "resident": "r/main.f90"},
        ],
        "entries": [str(entry)],
    }
    assert resident_build.list_resident_sources(
        cast(PreparedProject, prepared), programs=(tmp_path / "main.f90",)
    ) == [
        Path("r/m.f90"),
        entry / "shared_interface.f90",
        entry / "shared_entry.cu",
    ]
