"""Invoke the public compiler command from this or a copied checkout."""

import json
import subprocess
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from compiler.tests.source_paths import NATIVE

ROOT = Path(__file__).resolve().parents[2]

STANDALONE_OUTPUTS = (
    "shared_entry.cu",
    "shared_interface.f90",
    "common_functions.cuh",
    "scoped_runtime.cu",
    "fort_scoped_memory.f90",
    "scoped-runtime.json",
)


def run_compiler(
    *arguments: str | Path,
    cwd: Path = ROOT,
    env: Mapping[str, str] | None = None,
    timeout: int | None = 60,
) -> subprocess.CompletedProcess[str]:
    """Capture both streams for refusals and successes."""
    return subprocess.run(
        [sys.executable, "-m", "compiler", *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def assert_standalone_outputs(output: Path, names: list[str]) -> None:
    """Check the reported standalone files against the output directory."""
    assert set(STANDALONE_OUTPUTS) <= set(names)
    assert {path.name for path in output.iterdir()} == set(names)
    assert {
        "generated_code.cu",
        "generated_cpp_impl.cpp",
        "generated_interface.f90",
    }.isdisjoint(names)


@cache
def _collect_output_names() -> tuple[str, ...]:
    """Collect every standalone output once per test worker."""
    with TemporaryDirectory() as directory:
        output = Path(directory)
        result = run_compiler(
            "-i",
            NATIVE / "fill_array.f90",
            "-k",
            "fill_array",
            "-o",
            output,
            "--json",
        )
        assert result.returncode == 0, result.stderr
        names = json.loads(result.stdout)["outputs"]
        assert_standalone_outputs(output, names)
        return tuple(names)


@contextmanager
def preserved_outputs(
    output: Path, *, existing: bool = True
) -> Generator[None, None, None]:
    """A refusal must preserve every file or leave the directory absent."""
    if not existing:
        assert not output.exists()
        yield
        assert not output.exists()
        return

    output.mkdir()
    before = {
        name: f"original {name}\n".encode() for name in _collect_output_names()
    }
    for name, data in before.items():
        (output / name).write_bytes(data)
    yield
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
