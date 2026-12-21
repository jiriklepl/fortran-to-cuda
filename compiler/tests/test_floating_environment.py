"""
Runtime initialization preserves the original thread's flags and trap mask.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import LANGUAGE


@pytest.mark.native
def test_runtime_environment_restores_flags_rounding_and_traps(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires a native C++ compiler")
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    source = LANGUAGE / "floating_environment.cpp"
    binary = tmp_path / "floating"
    for command in (
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(runtime),
            str(source),
            "-o",
            str(binary),
        ],
        [str(binary)],
    ):
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, result.stdout + result.stderr
