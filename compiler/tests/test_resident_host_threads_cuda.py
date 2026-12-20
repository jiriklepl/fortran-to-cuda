"""
An epoch narrows the OpenMP team to FORT_RESIDENT_HOST_THREADS and gives the
count back when it ends.

A stay for a part of the computation is an epoch that keeps the team, and what
registered with the domain is told when it closes.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import RESIDENT

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.mark.cuda
def test_team_is_narrowed_only_while_epoch_lasts(tmp_path):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    host = shutil.which("g++-14") or shutil.which("g++")
    fc = shutil.which("gfortran-15") or shutil.which("gfortran")
    if not Path(nvcc).exists() or not all((host, fc)):
        pytest.skip("CUDA/Fortran toolchain unavailable")
    cuda = RESIDENT / "available.cu"
    source = RESIDENT / "host_threads.f90"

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
                "-Xcompiler=-fopenmp",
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
                "-fopenmp",
                "-ffree-line-length-none",
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    binary = tmp_path / "run"
    run(
        [
            nvcc,
            "-ccbin",
            host,
            *objects,
            "-lgfortran",
            "-lgomp",
            "-o",
            str(binary),
        ]
    )

    def run_with_host_threads(value):
        """
        Run the program with FORT_RESIDENT_HOST_THREADS set to `value`.

        None leaves the variable unset.
        """
        env = {
            key: item
            for key, item in os.environ.items()
            if key != "FORT_RESIDENT_HOST_THREADS"
        }
        if value is not None:
            env["FORT_RESIDENT_HOST_THREADS"] = value
        return subprocess.run(
            [str(binary)], env=env, text=True, capture_output=True, timeout=60
        )

    result = run_with_host_threads("2")
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr

    # What registered twice is told once, after the epoch that the close ended.
    stays = [
        "unwanted",
        "F",
        "inner",
        "T",
        "4",
        "after",
        "F",
        "epoch",
        "T",
        "closing",
        "F",
    ]
    assert result.stdout.split() == [
        *["inside", "2", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]

    # Without the variable, or with a count that would widen the team, nothing
    # changes.
    assert run_with_host_threads(None).stdout.split() == [
        *["inside", "4", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]
    assert run_with_host_threads("9").stdout.split() == [
        *["inside", "4", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]

    refused = run_with_host_threads("none")
    assert refused.returncode != 0
    assert (
        "FORT_RESIDENT_HOST_THREADS must be a positive integer"
        in refused.stderr
    )
