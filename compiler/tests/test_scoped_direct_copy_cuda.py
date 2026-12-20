"""
DIRECT uses exact DMA operations and preserves sparse mirrors and host holes.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import SCOPED

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def direct_executable(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")
    directory = tmp_path_factory.mktemp("scoped_direct_copy")
    client = SCOPED / "direct_copy.cu"
    target = directory / "run"
    result = subprocess.run(
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-ccbin",
            host,
            "-arch=sm_86",
            "-DFORT_SCOPE_TEST_FAULTS",
            "-I",
            str(RUNTIME),
            str(client),
            str(RUNTIME / "scoped_runtime.cu"),
            "-o",
            str(target),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return target


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["normal", "bytes", "budget"])
def test_direct_transport_exact_mirrors_without_staging(
    direct_executable, mode
):
    result = subprocess.run(
        [str(direct_executable), mode],
        capture_output=True,
        text=True,
        env={**os.environ, "FORT_RUNTIME_TRACE": "1"},
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
