"""Actual CUDA acceptance using separately compiled public-ABI consumers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import SCOPED

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def cuda_runtime_executable(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")

    directory = tmp_path_factory.mktemp("scoped_cuda")
    objects = []
    for name, source in (
        ("producer", SCOPED / "runtime/producer.cu"),
        ("consumer", SCOPED / "runtime/consumer.cu"),
        ("main", SCOPED / "runtime/main.cu"),
        ("runtime", RUNTIME / "scoped_runtime.cu"),
    ):
        target = directory / (name + ".o")
        command = [
            nvcc,
            "-std=c++17",
            "-ccbin",
            host,
            "-arch=sm_86",
            "-I",
            str(RUNTIME),
            "-c",
            str(source),
            "-o",
            str(target),
        ]
        if name == "runtime":
            command.insert(1, "-DFORT_SCOPE_TEST_FAULTS")
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        objects.append(str(target))
    result = subprocess.run(
        [nvcc, "-ccbin", host, *objects, "-o", str(directory / "run")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return directory / "run"


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    ["chain", "sections", "coalesced-stencil", "invocation-reuse", "lazy"],
)
def test_scoped_cuda_public_consumers(cuda_runtime_executable, mode):
    result = subprocess.run(
        [str(cuda_runtime_executable), mode],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.cuda
def test_native_only_and_empty_scope_with_cuda_devices_hidden(
    cuda_runtime_executable,
):
    import os

    result = subprocess.run(
        [str(cuda_runtime_executable), "lazy"],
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
    assert "initialize" not in result.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["close-publication", "publish-boundary"])
def test_close_combines_stream_ordered_retirement_without_delaying_host_boundary(
    cuda_runtime_executable, mode
):
    import os
    import re

    result = subprocess.run(
        [str(cuda_runtime_executable), mode],
        capture_output=True,
        text=True,
        env={**os.environ, "FORT_RUNTIME_TRACE": "1"},
        timeout=30,
    )
    (cuda_runtime_executable.parent / (mode + ".stdout")).write_text(
        result.stdout
    )
    (cuda_runtime_executable.parent / (mode + ".stderr")).write_text(
        result.stderr
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr
    expected_line = re.search(r"expected waits: (\d+)", result.stdout)
    observed_line = re.search(r"observed boundary waits: (\d+)", result.stdout)
    assert expected_line is not None
    assert observed_line is not None
    expected = int(expected_line[1])
    boundary_waits = int(observed_line[1])
    completions = [
        json.loads(line.removeprefix("FORT_SCOPED evidence "))
        for line in result.stderr.splitlines()
        if line.startswith("FORT_SCOPED evidence ")
    ]
    (completion,) = [
        event
        for event in completions
        if event["event"] == "completion_statistics"
    ]
    assert completion["complete"]
    assert completion["event_waits"] == boundary_waits
    assert completion["stream_waits"] == expected - boundary_waits
    assert (
        len(re.findall(r"^FORT_SCOPED wait ", result.stderr, re.MULTILINE))
        == expected
    )
    assert (
        len(re.findall(r"^FORT_SCOPED download ", result.stderr, re.MULTILINE))
        == 2
    )
