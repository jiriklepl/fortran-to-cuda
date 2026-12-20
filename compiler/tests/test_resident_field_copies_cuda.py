"""
A field copy must not land in host memory that a stale registration still
covers.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


# The program binds an array, frees it without telling the domain, and then
# binds fields of a list.
# The allocator hands the freed memory to the field copies, where the runtime
# still has the array registered.
def test_field_copies_step_around_memory_freed_array_left_registered(
    tmp_path,
):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    host = shutil.which("g++-14") or shutil.which("g++")
    fc = shutil.which("gfortran-15") or shutil.which("gfortran")
    if not Path(nvcc).exists() or not all((host, fc)):
        pytest.skip("CUDA/Fortran toolchain unavailable")
    cuda = RESIDENT / "available.cu"
    source = RESIDENT / "field_copies.f90"

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, timeout=300
        )
        assert result.returncode == 0, result.stdout + result.stderr

    objects = []
    for path in (cuda, RUNTIME / "scoped_runtime.cu"):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                nvcc,
                "-std=c++17",
                "-ccbin",
                host,
                "-I",
                str(RUNTIME),
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    for path in (
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        source,
    ):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                fc,
                "-ffree-line-length-none",
                "-fcheck=all",
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    binary = tmp_path / "run"
    run([nvcc, "-ccbin", host, *objects, "-lgfortran", "-o", str(binary)])
    result = subprocess.run(
        [str(binary)], text=True, capture_output=True, timeout=60
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS field copies avoid stale registrations" in result.stdout

    # Each round reports the first block it had to leave alone, with the array
    # that still holds it.
    reports = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("Resident storage overlap:")
    ]
    assert len(reports) == 2, result.stderr
    assert all("origin=test::points%cell" in line for line in reports)
    assert result.stderr.count("  registered: origin=test::gone") == 2
    assert result.stderr.count("The field copy takes other memory") == 2
