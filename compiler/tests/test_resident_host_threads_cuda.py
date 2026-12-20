"""
An epoch narrows the OpenMP team to FORT_RESIDENT_HOST_THREADS and gives the
count back when it ends.

A stay for a part of the computation is an epoch that keeps the team, and what
registered with the domain is told when it closes.
"""

import os
import subprocess

import pytest

from compiler.tests.source_paths import RESIDENT


@pytest.mark.cuda
def test_team_is_narrowed_only_while_epoch_lasts(tmp_path, scoped_cuda):
    binary = scoped_cuda.build_fortran_client(
        tmp_path,
        RESIDENT / "available.cu",
        RESIDENT / "host_threads.f90",
        "-fopenmp",
    )

    def run_with_host_threads(value):
        """
        Run the program with FORT_RESIDENT_HOST_THREADS set to `value`.

        None leaves the variable unset.
        """
        env = {
            key: item
            for key, item in os.environ.items()
            if key != "FORT_RESIDENT_HOST_THREADS"
        }
        if value is not None:
            env["FORT_RESIDENT_HOST_THREADS"] = value
        return subprocess.run(
            [str(binary)], env=env, text=True, capture_output=True, timeout=60
        )

    result = run_with_host_threads("2")
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr

    # What registered twice is told once, after the epoch that the close ended.
    stays = [
        "unwanted",
        "F",
        "inner",
        "T",
        "4",
        "after",
        "F",
        "epoch",
        "T",
        "closing",
        "F",
    ]
    assert result.stdout.split() == [
        *["inside", "2", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]

    # Without the variable, or with a count that would widen the team, nothing
    # changes.
    assert run_with_host_threads(None).stdout.split() == [
        *["inside", "4", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]
    assert run_with_host_threads("9").stdout.split() == [
        *["inside", "4", "outside", "4"] * 2,
        "kept",
        "4",
        *stays,
    ]

    refused = run_with_host_threads("none")
    assert refused.returncode != 0
    assert (
        "FORT_RESIDENT_HOST_THREADS must be a positive integer"
        in refused.stderr
    )
