"""
Queued tasks on CUDA: ordered effects, graph replay, parameter updates and
cleanup.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from compiler.tests.source_paths import SCOPED
from compiler.tests.test_scoped_runtime import RUNTIME


def _read_evidence(stderr: str) -> list[dict[str, Any]]:
    """Read the evidence records that a run traced to its error output."""
    return [
        json.loads(line.removeprefix("FORT_SCOPED evidence "))
        for line in stderr.splitlines()
        if line.startswith("FORT_SCOPED evidence ")
    ]


@pytest.fixture(scope="module")
def cuda_graph_executable(tmp_path_factory):
    prepared = os.environ.get("FORT_TEST_GRAPH_PREBUILT")
    if prepared:
        return Path(prepared)

    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")

    directory = tmp_path_factory.mktemp("scoped_graph_cuda")
    source = SCOPED / "graphs/replay.cu"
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
    ],
)
def test_real_cuda_graph_execution(cuda_graph_executable, mode):
    result = subprocess.run(
        [str(cuda_graph_executable), mode],
        capture_output=True,
        text=True,
        env={**os.environ, "FORT_RUNTIME_TRACE": "1"},
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr
    records = _read_evidence(result.stderr)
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
@pytest.mark.parametrize(
    ("mode", "capacity"),
    [
        ("capacity", "1"),
        ("evict_in_flight", "2"),
        ("create_failure_after_eviction", "1"),
    ],
)
def test_context_keeps_graphs_of_sequences_reached_last(
    cuda_graph_executable, mode, capacity
):
    result = subprocess.run(
        [str(cuda_graph_executable), mode],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "FORT_RUNTIME_TRACE": "1",
            "FORT_SCOPE_GRAPH_CACHE": capacity,
        },
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr
    records = _read_evidence(result.stderr)
    (graphs,) = [
        record for record in records if record["event"] == "graph_statistics"
    ]
    assert graphs["complete"]
    assert graphs["live_graphs"] == 0
    assert graphs["creations"] == graphs["destructions"]


@pytest.mark.cuda
def test_graph_noop_and_metadata_queries_need_no_device(cuda_graph_executable):
    result = subprocess.run(
        [str(cuda_graph_executable), "no_device"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "FORT_RUNTIME_TRACE": "1",
        },
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FORT_SCOPED initialize" not in result.stderr
