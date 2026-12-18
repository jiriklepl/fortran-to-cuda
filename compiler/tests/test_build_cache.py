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
    RuntimeLibrary,
    build_runtime_library,
    copy_compiler_checks,
    fill_cache_entry,
    write_runtime_import,
)
from compiler.resident.project import PreparedProject


def test_compiler_checks_come_without_entries_of_their_project(tmp_path):
    project = tmp_path / "runtime-library"
    configured = project / "build"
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
        CMAKE_PROJECT_NAME:STATIC=runtime

        //Value Computed by CMake
        runtime_IS_TOP_LEVEL:STATIC=ON

        //Directory under which to collect all populated package redirects
        //files
        CMAKE_FIND_PACKAGE_REDIRECTS_DIR:STATIC={configured}/CMakeFiles/pkg

        //CXX compiler flags for OpenMP parallelization
        OpenMP_CXX_FLAGS:STRING=-fopenmp
        """)
    )

    output = tmp_path / "app/build"
    output.mkdir(parents=True)
    copy_compiler_checks(configured, output)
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

    def fail(place):
        fills.append(place)
        raise RuntimeError("compile failed")

    with pytest.raises(RuntimeError):
        fill_cache_entry(tmp_path, "key", fail)

    entry = fill_cache_entry(tmp_path, "key", fills.append)
    assert entry == tmp_path / "key"
    assert fill_cache_entry(tmp_path, "key", fills.append) == entry
    assert fills == [entry, entry]


def test_processes_asking_for_one_key_wait_for_one_fill(tmp_path):
    fills = []

    def fill(place):
        fills.append(place)

        # Long enough for the other thread to ask meanwhile.
        time.sleep(0.5)
        (place / "library").write_text("")

    places = []
    threads = [
        threading.Thread(
            target=lambda: places.append(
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
    assert places == [tmp_path / "key"] * 2


@pytest.fixture
def fake_toolchain(tmp_path, monkeypatch):
    """Put stand-ins for CMake and the compilers on PATH; record configures."""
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
        lambda directory, **options: configured.append(directory),
    )
    return configured


def build_fake_runtime(directory, cache, **options):
    """Build the runtime library with the stand-ins of `fake_toolchain`."""
    return build_runtime_library(
        directory,
        cache=cache,
        fortran="fc",
        cxx="cxx",
        nvcc="nvcc",
        architecture="86",
        jobs=1,
        fortran_options=options.get("fortran_options", ("-O3",)),
        definitions=options.get("definitions", ()),
        strict_fp=options.get("strict_fp", True),
    )


def test_runtime_library_is_compiled_once_per_key(tmp_path, fake_toolchain):
    cache = tmp_path / "cache"
    first = build_fake_runtime(tmp_path / "a", cache)
    assert build_fake_runtime(tmp_path / "b", cache) == first
    assert fake_toolchain == [first.output.parent]
    assert first.archive == first.output / "libruntime_objects.a"
    assert first.modules == first.output / "runtime-modules"

    # Each option the runtime is compiled with is part of the key.
    others = {
        build_fake_runtime(tmp_path / "c", cache, **options).output
        for options in (
            {"fortran_options": ("-O3", "-fdefault-real-8")},
            {"definitions": ("DOUBLE",)},
            {"strict_fp": False},
        )
    }
    assert len(others) == 3
    assert first.output not in others
    assert len(fake_toolchain) == 4

    # A changed compiler is a new key.
    nvcc = tmp_path / "tools/nvcc"
    os.utime(nvcc, ns=(0, nvcc.stat().st_mtime_ns + 1))
    assert build_fake_runtime(tmp_path / "d", cache).output != first.output


def test_runtime_library_is_a_static_library_of_runtime_sources(
    tmp_path, fake_toolchain
):
    library = build_fake_runtime(tmp_path / "app", None)
    place = tmp_path / "app/runtime-library"
    assert fake_toolchain == [place]
    assert library.output == place / "build"

    text = (place / "CMakeLists.txt").read_text()
    assert "add_library(runtime_objects STATIC" in text
    assert f'"{place / "runtime/scoped_runtime.cu"}"' in text
    assert "project(runtime LANGUAGES C CXX Fortran CUDA)" in text


def test_runtime_import_names_archive_and_modules(tmp_path):
    library = RuntimeLibrary(
        tmp_path / "build",
        tmp_path / "build/libruntime_objects.a",
        tmp_path / "build/runtime-modules",
    )
    assert "\n".join(write_runtime_import(library)) == dedent(f"""\
        add_library(resident_runtime STATIC IMPORTED)
        set_target_properties(resident_runtime PROPERTIES
          IMPORTED_LOCATION "{tmp_path}/build/libruntime_objects.a"
          IMPORTED_LINK_INTERFACE_LANGUAGES "CXX;CUDA;Fortran"
          INTERFACE_INCLUDE_DIRECTORIES "{tmp_path}/build/runtime-modules"
          INTERFACE_LINK_LIBRARIES CUDA::cudart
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
