"""
Deferred CUDA tasks cross entries, own values and drain dependency closures.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import SCOPED
from compiler.tests.test_scoped_runtime import RUNTIME


@pytest.fixture(scope="module")
def cuda_queue_executable(tmp_path_factory):
    prepared = os.environ.get("FORT_TEST_QUEUE_PREBUILT")
    if prepared:
        return Path(prepared)

    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")

    directory = tmp_path_factory.mktemp("scoped_graph_queue_cuda")
    source = SCOPED / "graphs/queue.cu"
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
    result = subprocess.run(
        [str(cuda_queue_executable), mode],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr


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
    result = subprocess.run(
        [str(cuda_queue_executable), "trace_origins"],
        capture_output=True,
        text=True,
        timeout=20,
        env=environment,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr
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
