"""
The small applications the resident build is tested on, and the tools a test
that builds one needs.
"""

import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.project import ResidentProject, Selection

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


class CudaToolchain(NamedTuple):
    """The paths of the compilers a CUDA test builds with, and its device."""

    nvcc: str
    host: str
    fortran: str

    # The compute capability of the first device without its point, such as
    # `89` for 8.9.
    architecture: str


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
