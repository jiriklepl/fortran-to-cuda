"""
PolyBench/Fortran 1.0: every benchmark is described, prepared, built and run,
and its GPU build prints the checksums its native build prints.

The suite's archive is downloaded once per run, or taken from
``POLYBENCH_ARCHIVE``; without it the tests skip.
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.resident.application import build, load, prepare
from compiler.tests.resident_application_support import (
    count_build_jobs,
    find_fortran_compiler,
    require_cuda_toolchain,
    require_fortran,
)

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "polybench_describe", ROOT / "benchmarks/polybench/describe.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
describe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(describe)


class Coverage(NamedTuple):
    """What the compiler takes of the kernel of one benchmark."""

    entries: int

    # The nests of the source that the entries cover.
    nests: int

    # The loops that the compiler leaves to the host.
    rejected: int


COVERAGE = {
    "2mm": Coverage(1, 2, 0),
    "3mm": Coverage(1, 3, 0),
    "adi": Coverage(1, 6, 0),
    "atax": Coverage(1, 2, 0),
    "bicg": Coverage(1, 2, 0),
    "cholesky": Coverage(1, 1, 1),
    "correlation": Coverage(1, 4, 0),
    "covariance": Coverage(1, 3, 0),
    "doitgen": Coverage(1, 1, 0),
    "durbin": Coverage(2, 2, 1),
    "dynprog": Coverage(1, 1, 1),
    "fdtd-2d": Coverage(1, 4, 0),
    "fdtd-apml": Coverage(1, 1, 0),
    "floyd-warshall": Coverage(1, 1, 0),
    "gemm": Coverage(1, 1, 0),
    "gemver": Coverage(1, 4, 0),
    "gesummv": Coverage(1, 1, 0),
    "gramschmidt": Coverage(1, 2, 1),
    "jacobi-1d-imper": Coverage(1, 2, 0),
    "jacobi-2d-imper": Coverage(1, 2, 0),
    "lu": Coverage(1, 2, 0),
    "ludcmp": Coverage(1, 2, 2),
    "mvt": Coverage(1, 2, 0),
    "reg_detect": Coverage(4, 4, 0),
    "seidel-2d": Coverage(0, 0, 1),
    "symm": Coverage(1, 1, 0),
    "syr2k": Coverage(1, 2, 0),
    "syrk": Coverage(1, 2, 0),
    "trisolv": Coverage(0, 0, 1),
    "trmm": Coverage(0, 0, 1),
}

# The benchmarks whose GPU build launches kernels at the size the tests run.
ON_DEVICE = {
    "2mm",
    "3mm",
    "adi",
    "atax",
    "bicg",
    "cholesky",
    "correlation",
    "covariance",
    "doitgen",
    "durbin",
    "dynprog",
    "fdtd-2d",
    "fdtd-apml",
    "gemm",
    "gemver",
    "gesummv",
    "gramschmidt",
    "jacobi-1d-imper",
    "jacobi-2d-imper",
    "lu",
    "ludcmp",
    "mvt",
    "reg_detect",
    "symm",
    "syr2k",
    "syrk",
}

SIZE = "mini"


@pytest.fixture(scope="session")
def archive(tmp_path_factory):
    given = os.environ.get("POLYBENCH_ARCHIVE")
    if given:
        path = Path(given)
    else:
        path = (
            tmp_path_factory.mktemp("polybench")
            / "polybench-fortran-1.0.tar.gz"
        )
        try:
            with urllib.request.urlopen(describe.URL, timeout=60) as response:
                path.write_bytes(response.read())
        except (urllib.error.URLError, TimeoutError) as error:
            pytest.skip(
                f"PolyBench/Fortran is not available from {describe.URL}: {error}"
            )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == describe.SHA256
    return path


@pytest.fixture(scope="session")
def descriptions(archive, tmp_path_factory):
    return describe.describe(archive, tmp_path_factory.mktemp("descriptions"))


def test_the_suite_has_the_benchmarks_the_tests_expect(descriptions):
    assert set(descriptions) == set(COVERAGE)
    assert set(COVERAGE) >= ON_DEVICE


@pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
@pytest.mark.parametrize("name", sorted(COVERAGE))
def test_every_benchmark_prepares_what_the_compiler_takes_of_its_kernel(
    name, archive, descriptions, tmp_path
):
    prepare(
        load(descriptions[name]),
        {"polybench": archive},
        tmp_path / "build",
        variant=SIZE,
        fortran=require_fortran(),
    )
    summary = json.loads(
        (tmp_path / "build/resident/prepared.json").read_text()
    )["selection"]
    assert (
        summary["entries"],
        summary["nests"],
        len(summary["rejected"]),
    ) == COVERAGE[name]


@pytest.mark.cuda
@pytest.mark.parametrize("name", sorted(COVERAGE))
def test_every_benchmark_prints_its_native_checksums_from_the_device(
    name, archive, descriptions, tmp_path, build_cache
):
    nvcc, host, fortran, architecture = require_cuda_toolchain()
    application = load(descriptions[name])
    given = {"polybench": archive}
    prepared = prepare(
        application, given, tmp_path / "build", variant=SIZE, fortran=fortran
    )
    built = build(
        application,
        prepared,
        given,
        tmp_path / "build",
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=count_build_jobs(),
        cache=build_cache,
    )

    def run(executable, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        result = subprocess.run(
            [built["binaries"][executable]["path"]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env={**environment, **variables},
        )
        assert result.returncode == 0, result.stderr[-4000:]
        checksums = [
            line
            for line in result.stdout.splitlines()
            if line.startswith("checksum")
        ]
        assert checksums
        return checksums, result.stderr

    native, _ = run(name + "-native")
    resident, trace = run(name, FORT_RUNTIME_TRACE="1")
    assert resident == native
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    assert (launches > 0) == (name in ON_DEVICE)
