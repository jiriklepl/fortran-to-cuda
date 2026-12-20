"""
A domain whose caller states no budget takes it from the device or from
FORT_RESIDENT_DEVICE_BUDGET.
"""

import os
import subprocess

import pytest

from compiler.tests.source_paths import RESIDENT


@pytest.mark.cuda
def test_budget_follows_device_unless_it_is_stated(tmp_path, scoped_cuda):
    binary = scoped_cuda.build_fortran_client(
        tmp_path,
        RESIDENT / "default_budget/available.cu",
        RESIDENT / "default_budget/main.f90",
        "-fopenmp",
    )

    def run_with_budget(value):
        env = {
            key: item
            for key, item in os.environ.items()
            if key != "FORT_RESIDENT_DEVICE_BUDGET"
        }
        if value is not None:
            env["FORT_RESIDENT_DEVICE_BUDGET"] = value
        return subprocess.run(
            [str(binary)], env=env, text=True, capture_output=True, timeout=60
        )

    result = run_with_budget(None)
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")

    assert result.returncode == 0, result.stdout + result.stderr
    words = result.stdout.split()
    derived, free = int(words[1]), int(words[3])

    # What is free now, less the reserve of at least 512 MiB; other processes
    # may move it a little.
    assert 0 < derived <= free - (512 << 20) + (64 << 20)
    assert derived >= (free - (512 << 20)) * 7 // 8
    assert words[4:] == ["stated", "1048576"]

    # The variable replaces the derived value, not a budget the caller states.
    for value, expected in (
        ("3145728", 3145728),
        ("64K", 65536),
        ("5m", 5 << 20),
        ("1G", 1 << 30),
    ):
        words = run_with_budget(value).stdout.split()
        assert (words[1], words[4:]) == (str(expected), ["stated", "1048576"])
    for value in ("lots", "-5", "0", "12Q", "1.5G"):
        refused = run_with_budget(value)
        assert refused.returncode != 0
        assert (
            "FORT_RESIDENT_DEVICE_BUDGET must be a positive count of bytes"
            in refused.stderr
        )
