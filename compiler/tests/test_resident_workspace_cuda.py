"""
Integrated lifetime milestone: queued private work survives source returns.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.tests.source_paths import RESIDENT

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


@pytest.fixture(scope="module")
def workspace_program(tmp_path_factory) -> Path:
    """Build the program of the domain's lent storage; return it."""
    tmp_path = tmp_path_factory.mktemp("workspace")
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    fc = shutil.which("gfortran-15") or shutil.which("gfortran")
    if not all((nvcc, host, fc)):
        pytest.skip("CUDA/Fortran toolchain unavailable")
    cuda = RESIDENT / "workspace/worker.cu"
    source = RESIDENT / "workspace/main.f90"

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, timeout=180
        )
        assert result.returncode == 0, result.stdout + result.stderr

    objects = []
    for path in (cuda, RUNTIME / "scoped_runtime.cu"):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_86",
                "-ccbin",
                host,
                "-I",
                str(RUNTIME),
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    for path in (
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        source,
    ):
        obj = tmp_path / (path.stem + ".o")
        run(
            [
                fc,
                "-ffree-line-length-none",
                "-fcheck=all",
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
        objects.append(str(obj))
    binary = tmp_path / "run"
    run([nvcc, "-ccbin", host, *objects, "-lgfortran", "-o", str(binary)])
    return binary


@pytest.mark.cuda
def test_domain_owned_workspace(workspace_program):
    binary = workspace_program
    env = {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    result = subprocess.run(
        [str(binary)], env=env, text=True, capture_output=True, timeout=30
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS domain-owned workspace" in result.stdout
    downloads = re.findall(
        r"FORT_SCOPED download .*?bytes=(\d+)", result.stderr
    )
    assert [int(n) for n in downloads] == [257 * 13 * 3 * 8] * 2
    nested = subprocess.run(
        [str(binary), "overlap"], text=True, capture_output=True, timeout=30
    )
    assert nested.returncode == 0, nested.stdout + nested.stderr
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
    result = subprocess.run(
        [str(workspace_program), "retire"],
        env={**os.environ, "FORT_RESIDENT_WORK_SHAPES": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip("CUDA device unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS retired slot" in result.stdout
