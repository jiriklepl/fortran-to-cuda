"""Check deterministic generation and compile generated CUDA with nvcc."""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from compiler.tests.source_paths import NATIVE, STENCILS

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILES = (
    "shared_entry.cu",
    "shared_interface.f90",
    "common_functions.cuh",
    "scoped_runtime.cu",
    "fort_scoped_memory.f90",
    "scoped-runtime.json",
)

LONG_PROCEDURE = "native_long_procedure_" + "x" * 41


@dataclass(frozen=True)
class Case:
    """An Entry and its source file."""

    name: str
    entry: str
    source: Path


CASES = [
    Case("fill", "fill_array", NATIVE / "fill_array.f90"),
    Case("scale", "scale_array", NATIVE / "scale_array.f90"),
    Case("halo", "native_halo", NATIVE / "native_halo.f90"),
    Case("order", "native_order", NATIVE / "native_order.f90"),
    Case("literals", "native_literals", NATIVE / "native_literals.f90"),
    Case("half_bound", "native_half_bound", NATIVE / "native_half_bound.f90"),
    Case("shadow", "native_shadow", NATIVE / "native_shadow.f90"),
    Case("long_names", LONG_PROCEDURE, NATIVE / "native_long_names.f90"),
    Case("imperfect", "native_imperfect", NATIVE / "native_imperfect.f90"),
    Case("carried", "native_carried", NATIVE / "native_carried.f90"),
    Case(
        "host_coherence",
        "native_host_coherence",
        NATIVE / "native_host_coherence.f90",
    ),
    Case(
        "stride_positive",
        "native_strides",
        NATIVE / "strides/native_strides.f90",
    ),
    Case(
        "integer_rank5",
        "native_integer_rank5",
        NATIVE / "integer_rank5/native_integer_rank5.f90",
    ),
    Case(
        "nonaffine",
        "native_nonaffine",
        NATIVE / "nonaffine/native_nonaffine.f90",
    ),
    Case("square", "native_square", NATIVE / "square/native_square.f90"),
    Case(
        "device_bounds",
        "native_device_bounds",
        NATIVE / "device_bounds/native_device_bounds.f90",
    ),
    Case(
        "single_precision",
        "native_single_precision",
        NATIVE / "single_precision/native_single_precision.f90",
    ),
    *[Case(name, name, source) for name, source in STENCILS.items()],
]


def _run(
    command: Sequence[str | Path],
    cwd: Path,
    *,
    timeout: int = 120,
    threads: int = 2,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(arg) for arg in command],
        cwd=cwd,
        env={
            **os.environ,
            "OMP_NUM_THREADS": str(threads),
            "OMP_DYNAMIC": "FALSE",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"Command: {command}\n{result.stdout}\n{result.stderr}"
    )
    return result


def _require_tool(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        pytest.skip(f"Native capability unavailable: {name} is not installed")
    return executable


def _generate(
    case: Case, output: Path, *, verbose: bool = False, opt_level: int = 1
) -> dict:
    command = [
        sys.executable,
        "-m",
        "compiler",
        "--input",
        str(case.source),
        "--kernel",
        case.entry,
        "--output-dir",
        str(output),
        "--opt-level",
        str(opt_level),
    ]
    if verbose:
        command.append("--verbose")
    command.append("--json")
    return json.loads(_run(command, ROOT).stdout)


@dataclass(frozen=True)
class Generated:
    case: Case
    directory: Path
    opt_level: int
    report: dict


@pytest.fixture(
    scope="module",
    params=[(case, opt_level) for case in CASES for opt_level in (0, 1)],
    ids=lambda item: f"{item[0].name}-opt{item[1]}",
)
def generated(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Generated:
    case, opt_level = request.param
    directory = tmp_path_factory.mktemp(f"native_{case.name}_opt{opt_level}")
    output = directory / "generated"
    report = _generate(case, output, opt_level=opt_level)
    return Generated(case, output, opt_level, report)


def test_generation_is_deterministic(
    generated: Generated, tmp_path: Path
) -> None:
    for verbose in (False, True):
        output = tmp_path / ("verbose" if verbose else "normal")
        _generate(
            generated.case,
            output,
            verbose=verbose,
            opt_level=generated.opt_level,
        )
        for filename in OUTPUT_FILES:
            assert (output / filename).read_bytes() == (
                generated.directory / filename
            ).read_bytes(), filename

    if generated.case.name in ("CDU", "CDV", "CDW"):
        cuda = (generated.directory / "shared_entry.cu").read_text()
        assert len(re.findall(r"\b__global__\s+void\b", cuda)) == (
            4 if generated.opt_level == 0 else 1
        )


@pytest.mark.parametrize(
    "existing_outputs", [False, True], ids=["new-directory", "existing-outputs"]
)
@pytest.mark.parametrize(
    "entry",
    [
        "native_recurrence",
        "native_indirect_conflict",
        "native_square_collision",
    ],
)
def test_rejected_program_preserves_outputs(
    tmp_path: Path, entry: str, *, existing_outputs: bool
) -> None:
    output = tmp_path / "output"
    expected = (
        {filename: f"original {filename}\n" for filename in OUTPUT_FILES}
        if existing_outputs
        else {}
    )
    if existing_outputs:
        output.mkdir()
        for filename, contents in expected.items():
            (output / filename).write_text(contents)
    source = NATIVE / f"{entry}.f90"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "--input",
            str(source),
            "--kernel",
            entry,
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0, result.stdout
    assert re.search(rf"{entry}\.f90:\d+", result.stderr), result.stderr
    assert "arr" in result.stderr, result.stderr
    actual = (
        {path.name: path.read_text() for path in output.iterdir()}
        if output.exists()
        else {}
    )
    assert actual == expected


@pytest.fixture(scope="module")
def cuda_object(generated: Generated) -> Path:
    compiler = _require_tool("nvcc")
    directory = generated.directory.parent / "cuda"
    directory.mkdir()
    destination = directory / "generated.o"
    _run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "--fmad=false",
            "--ftz=false",
            "--prec-div=true",
            "--prec-sqrt=true",
            "-Xcompiler=-ffp-contract=off,-fopenmp",
            "-I",
            generated.directory,
            "-c",
            generated.directory / "shared_entry.cu",
            "-o",
            destination,
        ],
        directory,
    )
    return destination


@pytest.mark.cuda
def test_cuda_compiles(cuda_object: Path) -> None:
    assert cuda_object.stat().st_size > 0
