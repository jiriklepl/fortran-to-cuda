"""
The small applications the resident build is tested on, and the tools a test
that builds one needs.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from compiler.resident.project import (
    PreparedProject,
    ResidentProject,
    Selection,
)

BOX = Path(__file__).resolve().parent / "apps/box"
UNITS = (
    "params",
    "fields",
    "boundaries",
    "sources",
    "stepper",
    "diagnostics",
    "main",
)


def make_box_project(sources=BOX, *, defines=("DOUBLE",)):
    """
    Build the whole description the box needs: its sources, its selection and a
    precision.
    """
    return ResidentProject(
        sources=tuple(Path(sources) / (name + ".f90") for name in UNITS),
        # The copies of a periodic direction do not meet from two cells on: the
        # compiler finds that condition and the entry checks it.
        # Each accumulating loop of the sources becomes three nests: partial
        # results of a short loop, and partial results and their fold for a long
        # one.
        selection=Selection(
            (
                "stepper::diffuse",
                "stepper::store",
                "boundaries::*",
                "sources::inject",
                "sources::sense",
                "sources::range",
                "diagnostics::summary",
                "diagnostics::peak",
            ),
            minimum_nests=16,
        ),
        defines=defines,
    )


def find_fortran_compiler():
    return shutil.which("gfortran-15") or shutil.which("gfortran")


def require_fortran():
    """
    Find the Fortran compiler, for a test that its module or marker skips
    without one.
    """
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")

    return fortran


def run_before_and_after(tmp_path, source, main, rewritten):
    """
    Build `source` and `rewritten`, each with the program `main`, by GNU
    Fortran, and return what each prints.
    """
    fortran = require_fortran()
    printed = []
    for name, text in (("before", source), ("after", rewritten)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "all.f90").write_text(text + main)
        subprocess.run(
            [fortran, "all.f90", "-o", "run"], cwd=directory, check=True
        )
        printed.append(
            subprocess.run(
                ["./run"],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.split()
        )
    return printed


def run_fortran_program(directory: Path, texts: Sequence[str]) -> str:
    """
    Build the texts, in order, as one program with GNU Fortran, run it, and
    return what it prints.

    ``directory`` is made for the build.
    """
    directory.mkdir()
    (directory / "all.f90").write_text("".join(texts))
    built = subprocess.run(
        [require_fortran(), "all.f90", "-o", "run"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        ["./run"], cwd=directory, capture_output=True, text=True, check=True
    ).stdout


def read_compiler_report(directory: str | Path) -> dict[str, Any]:
    """
    Read the compiler report of an **Entry** of a preparation.

    `directory` is one that the preparation's result lists under `entries`.
    """
    return json.loads((Path(directory) / "compiler-report.json").read_text())


def read_compiler_reports(prepared: PreparedProject) -> list[dict[str, Any]]:
    """
    Read the compiler report of each **Entry** of a preparation, in the order of
    its result's `entries`.
    """
    return [read_compiler_report(entry) for entry in prepared["entries"]]


def read_execution_plans(prepared: PreparedProject) -> list[str]:
    """Read the execution plan of each **Entry** from its compiler report."""
    return [
        report["execution_plan"] for report in read_compiler_reports(prepared)
    ]


def read_entry_source(directory: str | Path) -> str:
    """
    Read the source that an **Entry** of a preparation was compiled from.

    `directory` is one that the preparation's result lists under `entries`.
    The source is the one that the entry's compiler report names, such as
    `.../prepared/extracted/fort_inline_c4dac517a7f2.f90`.
    Fails the test when the report names no source that exists.
    """
    # The directory of the source may hold others, and its file system decides
    # which of them it lists first.
    report = Path(directory) / "compiler-report.json"
    source = read_compiler_report(directory).get("scoped", {}).get("source")
    if source is None or not Path(source).is_file():
        pytest.fail(f"{report} names no source that exists: {source!r}")

    return Path(source).read_text()


class CudaToolchain(NamedTuple):
    """The paths of the compilers a CUDA test builds with, and its device."""

    nvcc: str
    host: str
    fortran: str

    # The compute capability of the first device without its point, such as
    # `89` for 8.9.
    architecture: str


def count_build_jobs() -> int:
    """
    Count the compiler processes one build runs at a time.

    The test workers of a run share the CPUs: with 12 CPUs and 4 workers, 3.
    """
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return max(1, (os.cpu_count() or 1) // workers)


def require_cuda_toolchain():
    """
    Find the CUDA, C++ and Fortran compilers and the device's architecture.

    Skips the test that lacks one.
    """
    nvcc, host, fortran = (
        shutil.which("nvcc"),
        shutil.which("g++-14") or shutil.which("g++"),
        find_fortran_compiler(),
    )
    if (
        nvcc is None
        or host is None
        or fortran is None
        or not all(
            (
                shutil.which("cmake"),
                shutil.which("ninja"),
                shutil.which("nvidia-smi"),
            )
        )
    ):
        pytest.skip("CUDA, Fortran, CMake and Ninja are required")

    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode or not probe.stdout.strip():
        pytest.skip("CUDA device unavailable")

    return CudaToolchain(
        nvcc,
        host,
        fortran,
        architecture=probe.stdout.splitlines()[0].strip().replace(".", ""),
    )


RELAX = Path(__file__).resolve().parent / "apps/relax/relax.f90"


def make_relax_project():
    """
    Describe a solver written as one main program and one external procedure,
    both selected.
    """
    return ResidentProject(
        sources=(RELAX,),
        selection=Selection(
            ("$program::relax", "$external::damp"), minimum_nests=12
        ),
    )
