"""Fixtures that the compiler's tests share."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from compiler.frontend import saved_trees
from compiler.resident import application
from compiler.resident.build import (
    FORTRAN_OPTIONS,
    NATIVE,
    RESIDENT,
    Executable,
    Library,
    Toolchain,
    build_project,
    list_resident_sources,
)
from compiler.resident.project import PreparedProject
from compiler.tests import scoped_runtime_support as scoped
from compiler.tests.resident_application_support import (
    count_build_jobs,
    require_cuda_toolchain,
)
from compiler.tests.resident_host_entries_support import build_host_runtime


@pytest.fixture
def parse_anew(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Parse every text, for a test of the parser.

    A second run would otherwise load **Saved trees** and test nothing.
    """
    monkeypatch.setenv(saved_trees.VARIABLE, "0")


@pytest.fixture(scope="session")
def build_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    The **Build cache** that every test worker of this run shares.

    Under pytest-xdist each worker's base directory lies in the run's, where
    the cache goes.
    """
    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent
    return root / "build-cache"


@dataclass(frozen=True)
class ResidentBuilder:
    """Build resident programs with the test worker's **Toolchain**."""

    toolchain: Toolchain
    jobs: int
    cache: Path

    def get_fortran(self) -> str:
        """Return the compiler for preparing the project's sources."""
        return str(self.toolchain.fortran)

    def replace_fortran(self, compiler: str) -> "ResidentBuilder":
        """Keep this worker's settings with another Fortran compiler."""
        toolchain = replace(self.toolchain, fortran=Path(compiler).absolute())
        return replace(self, toolchain=toolchain)

    def __call__(
        self,
        prepared: PreparedProject,
        directory: Path,
        *,
        name: str,
        programs: Mapping[str, Path],
        native: bool = True,
        fortran_options: Sequence[str] = FORTRAN_OPTIONS,
        strict_fp: bool = True,
    ) -> dict[str, Path]:
        """Build each program and, by default, its ``-native`` control."""
        known = {
            Path(item["original"]).resolve(): Path(item["resident"])
            for item in prepared["sources"]
        }
        mains = {
            target: source.resolve() for target, source in programs.items()
        }
        missing = [str(path) for path in mains.values() if path not in known]
        if missing:
            raise ValueError(
                "Program sources are not project sources: " + ", ".join(missing)
            )

        resident = list_resident_sources(prepared, programs=mains.values())
        libraries = [Library(RESIDENT, tuple(resident), link=("CUDA::cudart",))]
        executables = [
            Executable(target, known[source], RESIDENT)
            for target, source in mains.items()
        ]
        if native:
            sources = tuple(
                path for path in known if path not in mains.values()
            )
            libraries.append(Library(NATIVE, sources))
            executables += [
                Executable(target + "-native", source, NATIVE)
                for target, source in mains.items()
            ]

        output = build_project(
            directory,
            name,
            libraries,
            executables,
            toolchain=self.toolchain,
            jobs=self.jobs,
            cache=self.cache,
            include_directories=sorted({path.parent for path in known}),
            definitions=prepared["defines"],
            fortran_options=fortran_options,
            strict_fp=strict_fp,
        )
        return {exe.name: output / exe.name for exe in executables}

    def build_application(self, description, prepared, given, directory):
        """Build an application prepared from a TOML description."""
        return application.build(
            description,
            prepared,
            given,
            directory,
            toolchain=self.toolchain,
            jobs=self.jobs,
            cache=self.cache,
        )


@pytest.fixture(scope="session", name="resident_builder")
def make_resident_builder(build_cache: Path) -> ResidentBuilder:
    """Use the shared **Build cache** and this worker's build jobs."""
    return ResidentBuilder(
        toolchain=require_cuda_toolchain(),
        jobs=count_build_jobs(),
        cache=build_cache,
    )


@pytest.fixture(
    params=[
        pytest.param((), id="no patterns"),
        pytest.param(("MPI_*",), id="MPI patterns"),
    ]
)
def mpi_patterns(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """
    The ``outside_code`` patterns of a test beside ``use mpi``: none, then
    those of the MPI routines. A test that takes them runs with each.
    """
    return request.param


@pytest.fixture(scope="session", name="reference_runtime")
def build_reference_runtime(build_cache: Path) -> Path:
    """Return the directory containing the reference object and library."""
    return scoped.build_reference_runtime(build_cache)


@pytest.fixture(scope="session", name="host_runtime")
def provide_host_runtime(
    build_cache: Path, reference_runtime: Path
) -> tuple[str, ...]:
    """Return the options for programs whose **Entries** run on the host."""
    return build_host_runtime(build_cache, reference_runtime)


@pytest.fixture(scope="session", name="runtime")
def load_runtime(reference_runtime: Path):
    """Load one reference library for this worker."""
    return scoped.load_scoped_library(
        reference_runtime / "runtime.so", reference=True
    )


@pytest.fixture(scope="session", name="scoped_cuda")
def build_scoped_cuda(build_cache: Path) -> scoped.ScopedCudaRuntime:
    """Share the scoped CUDA object among workers and their clients."""
    return scoped.build_cuda_runtime(build_cache)
