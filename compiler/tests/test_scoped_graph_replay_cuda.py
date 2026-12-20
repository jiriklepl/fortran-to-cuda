"""
Queued tasks on CUDA: ordered effects, graph replay, parameter updates and
cleanup.
"""

from __future__ import annotations

import os

import pytest

from compiler.tests.scoped_runtime_support import read_evidence, run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="cuda_graph_executable")
def build_cuda_graph_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("cuda_graph_executable")
    return scoped_cuda.build_scoped_client(
        directory, SCOPED / "graphs/replay.cu"
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("mode", "capacity"),
    [
        *[
            pytest.param(mode, None, id=mode)
            for mode in (
                "replay",
                "rebind",
                "topology",
                "partial",
                "invalid",
                "create_failure",
                "update_failure",
                "launch_failure",
                "direct_failure",
                "one_shot",
                "long_group",
                "forget",
            )
        ],
        ("capacity", "1"),
        ("evict_in_flight", "2"),
        ("create_failure_after_eviction", "1"),
    ],
)
def test_real_cuda_graph_execution(cuda_graph_executable, mode, capacity):
    environment = {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    if capacity is not None:
        environment["FORT_SCOPE_GRAPH_CACHE"] = capacity
    result = run_client(cuda_graph_executable, mode, environment)
    records = read_evidence(result.stderr)
    graphs = [
        record for record in records if record["event"] == "graph_statistics"
    ]
    if mode != "invalid":
        assert len(graphs) == 1
        assert graphs[0]["complete"]
        assert graphs[0]["live_graphs"] == 0
        assert graphs[0]["creations"] == graphs[0]["destructions"]
    if mode == "launch_failure":
        # Disposal destroys the graph whose launch failed.
        assert graphs[0]["creations"] == 1
    if mode == "one_shot":
        assert "FORT_SCOPED graph_warmup_direct bytes=2 " in result.stderr
        assert "FORT_SCOPED graph_submit " not in result.stderr
        assert graphs[0]["creations"] == graphs[0]["instantiations"] == 0
        (queue,) = [
            record
            for record in records
            if record["event"] == "command_queue_statistics"
        ]
        assert queue["direct_submissions"] == 1
        assert queue["direct_kernels"] == 2
        assert queue["graph_resource_fallbacks"] == 0


@pytest.mark.cuda
def test_graph_noop_and_metadata_queries_need_no_device(cuda_graph_executable):
    result = run_client(
        cuda_graph_executable,
        "no_device",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "", "FORT_RUNTIME_TRACE": "1"},
        skip_unavailable=False,
    )
    assert "FORT_SCOPED initialize" not in result.stderr
