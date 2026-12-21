"""
Queued CUDA launches preserve ordered effects, argument values and cleanup.
"""

from __future__ import annotations

import os

import pytest

from compiler.tests.resident_application_support import count_launches
from compiler.tests.scoped_runtime_support import read_evidence, run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="cuda_launch_executable")
def build_cuda_launch_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("cuda_launch_executable")
    return scoped_cuda.build_scoped_client(
        directory, SCOPED / "launches/launches.cu"
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    [
        "repeat",
        "rebind",
        "change_function",
        "partial",
        "invalid",
        "direct_failure",
        "one_shot",
        "long_group",
        "forget",
    ],
)
def test_real_cuda_launches(cuda_launch_executable, mode):
    environment = {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    result = run_client(cuda_launch_executable, mode, environment)

    (stats,) = read_evidence(result.stderr)
    assert stats["event"] == "statistics"
    assert stats["complete"]
    assert stats["stats_version"] == 2

    for counter in (
        "graphs_enabled",
        "creations",
        "instantiations",
        "rebuilds",
        "graph_submissions",
        "replays",
        "parameter_updates",
        "logical_kernels",
        "live_graphs",
        "destructions",
        "graph_resource_fallbacks",
    ):
        assert stats[counter] == 0, counter

    assert (
        stats["direct_kernels"]
        == stats["launches"]
        == count_launches(result.stderr.splitlines())
    )
    assert stats["direct_submissions"] == stats["queue_submissions"]

    if mode == "one_shot":
        assert stats["direct_submissions"] == 1
        assert stats["direct_kernels"] == 2


@pytest.mark.cuda
def test_queue_noop_and_metadata_queries_need_no_device(cuda_launch_executable):
    result = run_client(
        cuda_launch_executable,
        "no_device",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "", "FORT_RUNTIME_TRACE": "1"},
        skip_unavailable=False,
    )
    assert "FORT_SCOPED initialize" not in result.stderr
