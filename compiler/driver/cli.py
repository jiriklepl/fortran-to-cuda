"""Command-line orchestration and output publication."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from compiler.analysis import format_plan
from compiler.driver.kernel_entry import (
    build_entry_report,
    collect_entry_outputs,
    compile_entry,
    write_entry_outputs,
)
from compiler.driver.options import CompilerOptions
from compiler.emission.common.resources import read_scoped_runtime
from compiler.ir import CompilationError, format_ir
from compiler.offload.config import OffloadConfig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m compiler",
        description="Generate CUDA / C++ / Fortran code from a Fortran subroutine.",
    )
    parser.add_argument(
        "--input", "-i", metavar="FILE", help="Input Fortran source file."
    )
    parser.add_argument(
        "--kernel",
        "-k",
        metavar="NAME",
        help="Entry subroutine name or module::name (case-insensitive).",
    )
    parser.add_argument(
        "--emit-scoped-runtime",
        action="store_true",
        help="Emit the versioned common memory runtime and build manifest; no input required.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print generation results as JSON.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=".",
        metavar="DIR",
        help="Directory for all generated output files (default: current directory).",
    )
    parser.add_argument(
        "--common-header",
        default="common_functions.cuh",
        metavar="FILE",
        help="Common functions header output filename (default: common_functions.cuh).",
    )
    parser.add_argument(
        "--opt-level",
        type=int,
        choices=(0, 1),
        default=1,
        help="Optimization level: 0 turns fusion and scalar motion off, and still applies distribution "
        "or interchange to a nest where that lets more of it run in parallel; 1 enables checked "
        "scalar motion, fusion, addressing and the auto schedule (default).",
    )
    parser.add_argument(
        "--schedule",
        choices=("source", "auto"),
        help="Axis policy (default: auto at level 1, source at 0).",
    )
    parser.add_argument(
        "--indexing",
        choices=("source", "auto"),
        help="Array addressing: source INTEGER arithmetic or proved wide indices (default: auto at "
        "level 1, source at 0).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print normalized IR, transformations, schedules, addressing proofs, ordered regions, "
        "legality, and memory operations.",
    )
    parser.add_argument(
        "--host-threads",
        type=int,
        default=4,
        help="Total host-thread budget, including GPU coordination.",
    )
    args = parser.parse_args()
    if args.emit_scoped_runtime:
        if args.input or args.kernel:
            parser.error(
                "--emit-scoped-runtime cannot be combined with --input or --kernel"
            )
    elif not args.input:
        parser.error("--input is required unless --emit-scoped-runtime is used")
    elif not args.kernel:
        parser.error("--kernel is required")
    return args


def _build_offload_config(args: argparse.Namespace) -> OffloadConfig:
    """
    Build the offload configuration that the arguments ask for.

    Raises a CompilationError for a configuration that they do not allow.
    """
    try:
        return OffloadConfig(args.host_threads)
    except ValueError as error:
        raise CompilationError(str(error)) from error


def main() -> None:
    args = _parse_args()

    if args.emit_scoped_runtime:
        outputs, manifest = read_scoped_runtime()
        outputs["scoped-runtime.json"] = json.dumps(manifest, indent=2) + "\n"
        output_dir = Path(args.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in outputs.items():
            (output_dir / name).write_text(content, encoding="utf-8")
        report = {
            "supported": True,
            "reason": None,
            "outputs": list(outputs),
            "runtime": manifest,
        }
        print(
            json.dumps(report, indent=2)
            if args.json
            else f"Generated shared memory runtime in {output_dir}/"
        )
        return

    source_file = Path(args.input).resolve()
    try:
        if not source_file.exists():
            raise CompilationError(f"input file not found: {source_file}")

        options = CompilerOptions(
            opt_level=args.opt_level,
            schedule=args.schedule,
            indexing=args.indexing,
        )

        function, plan, sources = compile_entry(
            source_file,
            args.kernel,
            options=options,
            offload_config=_build_offload_config(args),
            common_header=args.common_header,
        )
        outputs = collect_entry_outputs(
            sources, common_header=args.common_header
        )
    except CompilationError as error:
        if args.json:
            print(
                json.dumps(
                    {
                        "kernel": args.kernel,
                        "supported": False,
                        "reason": str(error),
                        "outputs": [],
                    },
                    indent=2,
                )
            )
        raise SystemExit(f"error: {error}") from None

    if args.verbose:
        stream = sys.stderr if args.json else sys.stdout
        print("Normalized IR:", file=stream)
        print(format_ir(function), file=stream)
        print("\nExecution plan and dependence checks:", file=stream)
        print(format_plan(plan), file=stream)
        print(
            "\nMemory ownership: caller domain; shared entries use canonical handles and regional coherence.",
            file=stream,
        )

    # Publish only after every stage has validated and generated successfully.
    output_dir = write_entry_outputs(outputs, args.output_dir)

    if args.json:
        print(
            json.dumps(
                build_entry_report(args.kernel, plan, sources, outputs),
                indent=2,
            )
        )
    else:
        print(f"Generated files in {output_dir}/")
        for filename in outputs:
            print(f"  {filename}")


if __name__ == "__main__":
    main()
