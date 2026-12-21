"""
Two regions that write one array share a launch while their actual sections stay
apart.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission import read_common_header
from compiler.emission.common.resources import read_scoped_runtime
from compiler.emission.cuda.scoped import generate_scoped
from compiler.frontend import lower_file
from compiler.offload.config import OffloadConfig
from compiler.tests.source_paths import LANGUAGE

# Whether [1,3] and [n-1,n] meet depends on n, so the compiler leaves it to the
# runtime.
SOURCE = LANGUAGE / "merged_launch_sections/original.f90"

DRIVER = LANGUAGE / "merged_launch_sections/driver.cu"


@pytest.mark.cuda
def test_runtime_decides_whether_sections_of_one_array_share_launch(
    tmp_path,
):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit and host C++ compiler required")
    function, plan = prepare_function(
        lower_file(SOURCE, "entry"), options=CompilerOptions()
    )
    generated = generate_scoped(
        function, plan, OffloadConfig(), "common_functions.cuh"
    )
    assert [
        group["regions"]
        for group in generated.report["graph_execution"]["groups"]
        if len(group["regions"]) > 1
    ] == [[0, 1]]
    artifacts, _manifest = read_scoped_runtime()
    for name, content in artifacts.items():
        (tmp_path / name).write_text(content)
    (tmp_path / "common_functions.cuh").write_text(read_common_header())
    (tmp_path / "entry.cu").write_text(generated.cuda)
    (tmp_path / "driver.cu").write_text(
        DRIVER.read_text().replace("ENTRY", generated.report["entry"])
    )
    target = tmp_path / "test"
    build = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-ccbin",
            host,
            "-Xcompiler=-fopenmp",
            "-Xcompiler=-ffp-contract=off",
            "--fmad=false",
            "entry.cu",
            "scoped_runtime.cu",
            "driver.cu",
            "-o",
            str(target),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run(
        [str(target)], capture_output=True, text=True, timeout=60
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
