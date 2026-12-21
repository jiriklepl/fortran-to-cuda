"""
Integrated lifetime milestone: queued private work survives source returns.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import RESIDENT


@pytest.fixture(scope="module", name="workspace_program")
def build_workspace_program(tmp_path_factory, scoped_cuda) -> Path:
    """Build the program of the domain's lent storage; return it."""
    tmp_path = tmp_path_factory.mktemp("workspace")
    return scoped_cuda.build_fortran_client(
        tmp_path,
        RESIDENT / "workspace/worker.cu",
        RESIDENT / "workspace/main.f90",
        "-fcheck=all",
    )


@pytest.mark.cuda
def test_domain_owned_workspace(workspace_program):
    binary = workspace_program
    env = {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    result = run_client(binary, environment=env)
    assert "PASS domain-owned workspace" in result.stdout
    downloads = re.findall(
        r"FORT_SCOPED download .*?bytes=(\d+)", result.stderr
    )
    assert [int(n) for n in downloads] == [257 * 13 * 3 * 8] * 2
    nested = run_client(binary, "overlap", skip_unavailable=False)
    assert "PASS second use of a site" in nested.stdout
    rejected = subprocess.run(
        [str(binary), "status"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert rejected.returncode != 0
    assert (
        "Resident runtime failed: UNINITIALIZED (status 7)" in rejected.stderr
    )
    registered = r"Registered:.*origin=test::output.*real64.*bytes=\s*8.*persistent=\s*F.*257\s+13\s+3"
    for mode, message, requested in (
        (
            "type",
            "contract",
            r"integer32.*bytes=\s*4.*persistent=\s*F.*257\s+13\s+3",
        ),
        (
            "persistent",
            "contract",
            r"real64.*bytes=\s*8.*persistent=\s*T.*257\s+13\s+3",
        ),
        ("rank", "rank", r"real64.*bytes=\s*8.*persistent=\s*F.*10023"),
        (
            "shape",
            "shape",
            r"real64.*bytes=\s*8.*persistent=\s*F.*257\s+13\s+2",
        ),
    ):
        rejected = subprocess.run(
            [str(binary), mode],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        assert rejected.returncode != 0
        assert f"storage {message} changed inside an epoch" in rejected.stderr
        assert re.search(
            r"Resident storage conflict: address=\d+ domain=\d+ epoch=\d+",
            rejected.stderr,
        )
        assert re.search(registered, rejected.stderr)
        assert re.search(r"Requested:.*" + requested, rejected.stderr)
        expected_origin = "test::mask" if mode == "type" else "unknown"
        assert "origin=" + expected_origin in rejected.stderr


@pytest.mark.cuda
def test_slot_retired_under_held_kernels_keeps_their_results(
    workspace_program,
):
    result = run_client(
        workspace_program,
        "retire",
        {**os.environ, "FORT_RESIDENT_WORK_SHAPES": "1"},
    )
    assert "PASS retired slot" in result.stdout
