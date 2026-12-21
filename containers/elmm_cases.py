"""The maintained ELMM comparison cases and the outputs each run is compared on."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

HERE = Path(__file__).resolve().parent
CASE_NAMES = ("channel-simple", "channel", "sphere")
# The cases that one ELMM alone runs: the sphere's configuration turns on the momentum cut cells, which only the
# head of ELMM's branch momentum-cut-cells has, and its body comes from a source that only that description
# builds in (benchmarks/elmm/cut-cells.toml).
CASE_ELMM = {"sphere": "cut-cells"}
# The case of a run that names none: that of its ELMM's description, or channel-simple.
DEFAULT_CASES = {"cut-cells": "sphere"}


def default_case(elmm: str) -> str:
    """The case that a run of the given ELMM takes unless it is told otherwise."""
    return DEFAULT_CASES.get(elmm, "channel-simple")


def check_case(case: str, elmm: str) -> None:
    """Refuse a case that the given ELMM cannot run."""
    required = CASE_ELMM.get(case)
    if required is not None and required != elmm:
        raise ValueError(f"the case {case} runs only with --elmm {required}")


class Comparison[Compared](Protocol):
    """Compares the native and the observed value of one output file within the given tolerances."""

    def __call__(
        self,
        expected: Compared,
        observed: Compared,
        /,
        *,
        atol: float,
        rtol: float,
    ) -> Mapping[str, Any]: ...


def select_configuration(
    originals: Mapping[str, Path], case: str, config: Path | None = None
) -> Path:
    """The configuration directory of a maintained case, or of an explicit custom input."""
    if case not in CASE_NAMES:
        raise ValueError("unsupported ELMM case: " + case)
    if config is None:
        if case == "channel":
            config = originals["elmm"] / "examples/channel"
        else:
            config = HERE / "cases" / case
    source = config.resolve(strict=True)
    if source.is_file():
        source = source.parent
    if not (source / "main.conf").is_file():
        raise ValueError("Configuration needs main.conf: " + str(source))
    return source


def read_outputs[Output](
    directory: Path, reader: Callable[[Path], Output]
) -> dict[str, Output]:
    """Retain final fields and averaged fields when the application emits them."""
    paths = [directory / "out.vtk"]
    if (directory / "avg.vtk").is_file():
        paths.append(directory / "avg.vtk")
    return {path.name: reader(path) for path in paths}


def compare_outputs[Output](
    reference: Mapping[str, Output],
    observed: Mapping[str, Output],
    compare: Comparison[Output],
) -> dict[str, Any]:
    if reference.keys() != observed.keys():
        raise ValueError(
            "Final/averaged VTK output files differ from the native reference"
        )
    files = {
        name: compare(expected, observed[name], atol=1e-6, rtol=1e-5)
        for name, expected in reference.items()
    }
    return {
        "schema_version": 2,
        "passed": all(row["passed"] for row in files.values()),
        "atol": 1e-6,
        "rtol": 1e-5,
        "files": files,
        "note": "Final and available averaged VTK fields; float32 output, no float64 halo claim.",
    }
