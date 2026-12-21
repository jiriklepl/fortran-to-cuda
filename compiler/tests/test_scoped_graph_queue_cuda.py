"""
Deferred CUDA tasks cross entries, own values and drain dependency closures.
"""

from __future__ import annotations

import os
import re

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="cuda_queue_executable")
def build_cuda_queue_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("cuda_queue_executable")
    return scoped_cuda.build_scoped_client(
        directory, SCOPED / "graphs/queue.cu"
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    [
        "owned",
        "repeated",
        "selective",
        "war",
        "queue_off",
        "graphs_off",
        "resource_fallback",
        "launch_failure",
        "mirrors",
        "host_mirror",
        "long_mirrors",
        "pressure",
        "entry_observe",
        "entry_failure",
        "stable_parameters",
        "work_limit",
        "work_unlimited",
        "work_one",
        "dispose_queued",
        "rollover",
    ],
)
def test_deferred_real_cuda_queue(cuda_queue_executable, mode):
    run_client(cuda_queue_executable, mode, timeout=20)


@pytest.mark.cuda
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("allocation_failure", [None, "enqueue", "flush"])
def test_queued_launches_keep_original_provenance(
    cuda_queue_executable, graphs, allocation_failure
):
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(
        FORT_RUNTIME_TRACE="1", FORT_SCOPE_CUDA_GRAPHS="1" if graphs else "0"
    )
    if allocation_failure:
        environment["FORT_SCOPE_TEST_FAIL_TRACE_ALLOC"] = allocation_failure
    result = run_client(
        cuda_queue_executable, "trace_origins", environment, timeout=20
    )
    rows = [
        (match[1], dict(re.findall(r"(\w+)=([^\s]+)", match[2])))
        for line in result.stderr.splitlines()
        if (
            match := re.match(
                r"FORT_SCOPED (launch|graph_kernel|graph_submit|download) (.*)",
                line,
            )
        )
    ]
    launched = [
        row for event, row in rows if event in {"launch", "graph_kernel"}
    ]
    expected = (
        ["unknown"] * 9
        if allocation_failure
        else [char * 64 for char in "132465798"]
    )
    assert [row["implementation"] for row in launched] == expected
    assert all(row["bytes"] == "0" for row in launched)
    if not allocation_failure:
        assert all(row["procedure"] == "b" * 64 for row in launched)
    else:
        assert all(row["procedure"] == "unknown" for row in launched)
    assert sum(event == "launch" for event, _ in rows) == (3 if graphs else 9)
    assert sum(event == "graph_kernel" for event, _ in rows) == (
        6 if graphs else 0
    )
    assert sum(event == "graph_submit" for event, _ in rows) == (
        4 if graphs else 0
    )
    assert all(
        row["implementation"] == "f" * 64
        for event, row in rows
        if event == "download"
    )
