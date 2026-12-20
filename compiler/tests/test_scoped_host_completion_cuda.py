"""
Real delayed GPU work proves independent host tasks return before completion.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from compiler.tests.source_paths import SCOPED
from compiler.tests.test_scoped_runtime import RUNTIME


@pytest.fixture(scope="module")
def cuda_completion_executable(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")

    directory = tmp_path_factory.mktemp("scoped_host_completion_cuda")
    source = SCOPED / "host_completion.cu"
    objects = []
    for name, path in [
        ("runtime", RUNTIME / "scoped_runtime.cu"),
        ("client", source),
    ]:
        target = directory / (name + ".o")
        result = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-ccbin",
                host,
                "-arch=sm_86",
                "-I",
                str(RUNTIME),
                "-DFORT_SCOPE_TEST_FAULTS",
                "-c",
                str(path),
                "-o",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        objects.append(str(target))
    target = directory / "run"
    result = subprocess.run(
        [nvcc, "-ccbin", host, *objects, "-o", str(target)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return target


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    [
        "independent",
        "overlap",
        "disjoint",
        "read_mirror",
        "downloads",
        "failed_download",
        "observe_all",
        "reuse",
    ],
)
def test_host_completion_with_pending_real_gpu_work(
    cuda_completion_executable, mode
):
    result = subprocess.run(
        [str(cuda_completion_executable), mode],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.cuda
def test_host_only_has_no_cuda_initialization(cuda_completion_executable):
    result = subprocess.run(
        [str(cuda_completion_executable), "host_only"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "FORT_RUNTIME_TRACE": "1",
        },
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORT_SCOPED initialize" not in result.stderr
