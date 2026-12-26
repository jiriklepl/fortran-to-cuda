"""Build the small C++ and CUDA programs used by compiler tests."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def require_cxx() -> str:
    compiler = shutil.which("g++-14") or shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    return compiler


def compile_cpp(
    directory: Path,
    source: str | Path,
    *options: str,
    shared: bool = False,
    timeout: int = 60,
) -> Path:
    """Compile source text or an existing file and return the output path."""
    compiler = require_cxx()
    if isinstance(source, str):
        path = directory / "test.cpp"
        path.write_text(source)
    else:
        path = source
    target = directory / (
        "test.so" if shared else "test.o" if "-c" in options else "run"
    )
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            *options,
            *(("-shared", "-fPIC") if shared else ()),
            path,
            "-o",
            target,
        ],
        cwd=directory,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return target


def require_nvcc(*, host_only: bool = False) -> list[str]:
    """Use nvcc's default target when only the host code will run."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("CUDA toolkit required")
    host = require_cxx()
    if host_only:
        return [nvcc, "-ccbin", host]
    arch = os.environ.get("FORT_TEST_CUDA_ARCH")
    if not arch:
        arch = "sm_" + detect_compute_capability()
    return [nvcc, "-ccbin", host, "-arch=" + arch]


def detect_compute_capability() -> str:
    """Return the first device's compute capability as digits, e.g. 86."""
    if not shutil.which("nvidia-smi"):
        pytest.skip("nvidia-smi required to detect CUDA architecture")
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if probe.returncode or not probe.stdout.strip():
        pytest.skip("CUDA device unavailable")

    return probe.stdout.splitlines()[0].strip().replace(".", "")
