"""Section bounds are the exact integers, and say when they cannot be."""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import LANGUAGE


def test_wide_bounds_are_exact_integers_and_say_when_they_cannot_be(
    tmp_path,
):
    cxx = shutil.which("g++-14") or shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler required")

    build = subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            str(Path(__file__).resolve().parents[1] / "runtime"),
            str(WIDE),
            "-o",
            str(tmp_path / "wide"),
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    run = subprocess.run(
        [str(tmp_path / "wide")], text=True, capture_output=True, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        run.stdout.strip() == "CHECKS 200000 MISMATCHES 0 EDGES 1 0 1 0 0 0 1"
    )


# Bounds as the generated code writes them, against the same terms in the
# extended floating-point type that held them before: sums, products, quotients,
# least and greatest of sizes and bounds of the source.
WIDE = LANGUAGE / "offload_index.cpp"
