"""Actual CUDA acceptance using separately compiled public-ABI consumers."""

from __future__ import annotations

import pytest

from compiler.tests.scoped_runtime_support import read_evidence, run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="cuda_runtime_executable")
def build_cuda_runtime_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("cuda_runtime_executable")
    return scoped_cuda.build_scoped_client(
        directory,
        SCOPED / "runtime/producer.cu",
        SCOPED / "runtime/consumer.cu",
        SCOPED / "runtime/main.cu",
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    ["chain", "sections", "coalesced-stencil", "invocation-reuse", "lazy"],
)
def test_scoped_cuda_public_consumers(cuda_runtime_executable, mode):
    run_client(cuda_runtime_executable, mode)


@pytest.mark.cuda
def test_native_only_and_empty_scope_with_cuda_devices_hidden(
    cuda_runtime_executable,
):
    import os

    result = run_client(
        cuda_runtime_executable,
        "lazy",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "", "FORT_RUNTIME_TRACE": "1"},
        skip_unavailable=False,
    )
    assert "initialize" not in result.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["close-publication", "publish-boundary"])
def test_close_combines_stream_ordered_retirement_without_delaying_host_boundary(
    cuda_runtime_executable, mode
):
    import os
    import re

    result = run_client(
        cuda_runtime_executable, mode, {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    )
    expected_line = re.search(r"expected waits: (\d+)", result.stdout)
    observed_line = re.search(r"observed boundary waits: (\d+)", result.stdout)
    assert expected_line is not None
    assert observed_line is not None
    expected = int(expected_line[1])
    boundary_waits = int(observed_line[1])
    completions = read_evidence(result.stderr)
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
