"""
Actual stream ordering, exact mirrors, a workspace claim and fatal external-call
cleanup.
"""

from __future__ import annotations

import os
import re

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="domain_cuda_executable")
def build_domain_cuda_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("domain_cuda_executable")
    return scoped_cuda.build_scoped_client(directory, SCOPED / "domains.cu")


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode", ["chain", "reject", "poison", "empty", "eviction"]
)
def test_actual_domain_external_transaction(domain_cuda_executable, mode):
    environment = {
        **os.environ,
        "FORT_RUNTIME_TRACE": "1",
        "FORT_SCOPE_GRAPH_QUEUE": "1",
    }
    if mode == "empty":
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    result = run_client(domain_cuda_executable, mode, environment)
    if mode == "chain":
        uploads = re.findall(
            r"FORT_SCOPED upload buffer=(\d+) generation=7 bytes=(\d+)",
            result.stderr,
        )
        downloads = re.findall(
            r"FORT_SCOPED download buffer=(\d+) generation=7 bytes=(\d+)",
            result.stderr,
        )
        source_identity, produced_identity = "1", "2"
        assert uploads == [(source_identity, "64")]
        assert sum(int(size) for _identity, size in downloads) == 128
        assert (
            sum(
                int(size)
                for identity, size in downloads
                if identity == produced_identity
            )
            == 64
        )
        assert (
            sum(int(size) for identity, size in downloads if identity == "3")
            == 64
        )
        assert all(identity != source_identity for identity, _size in downloads)
        assert result.stderr.count("FORT_SCOPED close ") == 1
        assert result.stderr.count("FORT_SCOPED external_commit ") == 1
    if mode == "empty":
        assert "FORT_SCOPED allocate " not in result.stderr
        assert "FORT_SCOPED upload " not in result.stderr
        assert "FORT_SCOPED download " not in result.stderr
