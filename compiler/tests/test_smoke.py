"""Minimal CLI scaffolding; generated code is not compiled or executed."""

from pathlib import Path

import pytest

from compiler.tests.cli_support import run_compiler
from compiler.tests.source_paths import NATIVE


@pytest.mark.parametrize("entry", ["fill_array", "scale_array"])
def test_generate_trivial_entry(entry: str, tmp_path: Path) -> None:
    result = run_compiler(
        "--input",
        NATIVE / f"{entry}.f90",
        "--kernel",
        entry,
        "--output-dir",
        tmp_path,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    for filename in (
        "shared_entry.cu",
        "scoped_runtime.cu",
        "shared_interface.f90",
        "fort_scoped_memory.f90",
        "common_functions.cuh",
    ):
        assert (tmp_path / filename).read_text().strip(), filename

    assert "__global__" in (tmp_path / "shared_entry.cu").read_text()
