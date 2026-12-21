"""
Real delayed GPU work proves independent host tasks return before completion.
"""

from __future__ import annotations

import os

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="cuda_completion_executable")
def build_cuda_completion_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("cuda_completion_executable")
    return scoped_cuda.build_scoped_client(
        directory, SCOPED / "host_completion.cu"
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    [
        "restore",
        "exhaustion",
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
    run_client(cuda_completion_executable, mode, timeout=15)


@pytest.mark.cuda
def test_host_only_has_no_cuda_initialization(cuda_completion_executable):
    result = run_client(
        cuda_completion_executable,
        "host_only",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "", "FORT_RUNTIME_TRACE": "1"},
        skip_unavailable=False,
        timeout=15,
    )
    assert "FORT_SCOPED initialize" not in result.stderr
