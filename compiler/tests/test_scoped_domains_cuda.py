"""
Actual stream ordering, exact mirrors, a workspace claim and fatal external-call
cleanup.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

import pytest

from compiler.tests.source_paths import SCOPED
from compiler.tests.test_scoped_runtime import RUNTIME


@pytest.fixture(scope="module")
def domain_cuda_executable(tmp_path_factory):
    nvcc, host = (
        shutil.which("nvcc"),
        shutil.which("g++-14") or shutil.which("g++"),
    )
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")

    directory = tmp_path_factory.mktemp("domain_cuda")
    source = SCOPED / "domains.cu"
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
                "-c",
                str(path),
                "-o",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        (directory / (name + ".stdout")).write_text(result.stdout)
        (directory / (name + ".stderr")).write_text(result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        objects.append(str(target))
    target = directory / "run"
    result = subprocess.run(
        [nvcc, "-ccbin", host, *objects, "-o", str(target)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    (directory / "link.stdout").write_text(result.stdout)
    (directory / "link.stderr").write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    return target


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
    result = subprocess.run(
        [str(domain_cuda_executable), mode],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    directory = domain_cuda_executable.parent
    (directory / (mode + ".stdout")).write_text(result.stdout)
    (directory / (mode + ".stderr")).write_text(result.stderr)
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr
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
