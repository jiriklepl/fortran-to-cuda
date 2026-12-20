"""
The stream and memory pool of a context are created and destroyed whole, also
after a failure.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.emission.common.resources import read_scoped_runtime
from compiler.tests.source_paths import SCOPED

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def resource_program(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("cuda_resources")
    sources = SCOPED / "cuda_resources"
    binary = directory / "resources"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(sources),
            "-I",
            str(RUNTIME),
            str(sources / "main.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return binary


@pytest.mark.parametrize("mode", ["pools", "failures", "no-pools"])
def test_context_resources_are_created_and_destroyed_whole(
    resource_program, mode
):
    result = subprocess.run(
        [str(resource_program), mode],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_resource_header_is_published_by_independent_runtime_interface():
    sources, manifest = read_scoped_runtime()
    assert (
        sources["scoped_cuda_resources.hpp"]
        == (RUNTIME / "scoped_cuda_resources.hpp").read_text()
    )
    assert "scoped_cuda_resources.hpp" in manifest["headers"]
