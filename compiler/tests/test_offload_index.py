"""Section bounds are the exact integers, and say when they cannot be."""

import subprocess
from pathlib import Path

from compiler.tests.native_support import compile_cpp
from compiler.tests.source_paths import LANGUAGE


def test_wide_bounds_are_exact_integers_and_say_when_they_cannot_be(
    tmp_path,
):
    executable = compile_cpp(
        tmp_path,
        WIDE,
        "-O2",
        "-fsanitize=undefined",
        "-fno-sanitize-recover=all",
        "-I",
        str(Path(__file__).resolve().parents[1] / "runtime"),
    )

    run = subprocess.run(
        [executable], text=True, capture_output=True, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        run.stdout.strip() == "CHECKS 200000 MISMATCHES 0 EDGES 1 0 1 0 0 0 1"
    )


# Bounds as the generated code writes them, against the same terms in the
# extended floating-point type that held them before: sums, products, quotients,
# least and greatest of sizes and bounds of the source.
WIDE = LANGUAGE / "offload_index.cpp"
