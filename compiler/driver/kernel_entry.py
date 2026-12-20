"""Compile one entry to its shared sources and public report."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import NamedTuple

from compiler.analysis import format_plan
from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission import (
    GeneratedSources,
    generate_sources,
    read_common_header,
)
from compiler.emission.cuda.scoped import CUDA_SOURCE, FORTRAN_SOURCE
from compiler.frontend import lower_file
from compiler.ir import CompilationError, ExecutionPlan, FunctionIR
from compiler.offload.config import OffloadConfig


class CompiledEntry(NamedTuple):
    """An entry as compiled: its IR, its plan and its generated sources."""

    function: FunctionIR
    plan: ExecutionPlan
    sources: GeneratedSources


def compile_entry(
    source_file: Path,
    entry: str,
    *,
    options: CompilerOptions,
    offload_config: OffloadConfig,
    common_header: str = "common_functions.cuh",
) -> CompiledEntry:
    """
    Lower, schedule and emit one entry. Nothing is written.

    ``entry`` is the name of the subroutine in ``source_file``, such as
    ``scale``, or ``flow::scale`` with the name of its module.
    """
    function = lower_file(source_file, entry)
    function, plan = prepare_function(function, options=options)
    sources = generate_sources(
        function,
        plan,
        common_header=common_header,
        offload_config=offload_config,
    )
    if common_header in sources.artifacts:
        raise CompilationError(
            "common header filename conflicts with a shared runtime/entry artifact"
        )
    return CompiledEntry(function, plan, sources)


# Reads the header that every entry includes, once.
_read_common_header = cache(read_common_header)


def collect_entry_outputs(
    sources: GeneratedSources,
    *,
    common_header: str = "common_functions.cuh",
    runtime: bool = True,
) -> dict[str, str]:
    """
    Collect the files of a compiled entry, by name.

    They are its sources and the common header they include, and with
    ``runtime`` the scoped runtime they include as well, for a consumer that
    does not have it.
    """
    outputs = {common_header: _read_common_header()}
    outputs.update(
        sources.artifacts
        if runtime
        else {
            name: sources.artifacts[name]
            for name in (CUDA_SOURCE, FORTRAN_SOURCE)
        }
    )
    return outputs


def build_entry_report(
    entry: str,
    plan: ExecutionPlan,
    sources: GeneratedSources,
    outputs: Mapping[str, str],
) -> dict[str, object]:
    """Build the report of what a consumer needs to build and call the entry."""
    return {
        "kernel": entry,
        "artifact_schema_version": 2,
        "supported": True,
        "reason": None,
        "parallel_regions": len(plan.regions),
        "execution_plan": format_plan(plan),
        "outputs": list(outputs),
        "numerical_contract": sources.numerical_contract,
        "build_sources": [
            *[
                {**item, "role": "common_runtime"}
                for item in sources.scoped["runtime"]["sources"]
            ],
            {
                "path": "shared_entry.cu",
                "language": "cuda",
                "role": "shared_entry",
                "numerical_contract": sources.numerical_contract,
            },
            {
                "path": "shared_interface.f90",
                "language": "fortran",
                "role": "shared_entry",
            },
        ],
        "scoped": sources.scoped,
    }


class EmittedEntry(NamedTuple):
    """Compiled Entry, files in write order, resolved directory and report."""

    compiled: CompiledEntry
    outputs: dict[str, str]
    directory: Path
    report: dict[str, object]


def emit_entry(
    source_file: Path,
    entry: str,
    directory: Path,
    *,
    options: CompilerOptions,
    offload_config: OffloadConfig,
    common_header: str,
    runtime: bool = True,
) -> EmittedEntry:
    """Compile one Entry and write its files into ``directory``."""
    compiled = compile_entry(
        source_file,
        entry,
        options=options,
        offload_config=offload_config,
        common_header=common_header,
    )
    outputs = collect_entry_outputs(
        compiled.sources, common_header=common_header, runtime=runtime
    )
    report = build_entry_report(entry, compiled.plan, compiled.sources, outputs)
    destination = write_entry_outputs(outputs, directory)
    return EmittedEntry(compiled, outputs, destination, report)


def write_entry_outputs(
    outputs: Mapping[str, str], directory: str | Path
) -> Path:
    """
    Write the files of an entry into ``directory``, which is made if missing.

    Returns the resolved path of the directory.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, code in outputs.items():
        (directory / filename).write_text(code, encoding="utf-8")
    return directory
