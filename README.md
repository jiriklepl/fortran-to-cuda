# FTC · Fortran on the GPU

FTC turns loops in Fortran routines into CUDA kernels and keeps arrays on the GPU between calls.
A TOML file selects the routines and describes the build. FTC writes a separate copy of the sources
and leaves unsupported loops in Fortran. Build the original program alongside it to compare results.

## Setup

Use Python 3.12+ and GNU Fortran. Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group dev
```

## Adapting an application

Start with [CDU](benchmarks/cdu/cdu.toml), a self-contained advection benchmark.
To inspect generated code without CUDA, prepare a fresh output directory.

```bash
python -m compiler.resident benchmarks/cdu/cdu.toml --output out/cdu-preview \
    --fortran gfortran --prepare-only
```

Read `out/cdu-preview/resident/prepared.json` for the selected loops and rejection reasons.
Inspect the rewritten Fortran under `out/cdu-preview/resident/sources/`.

To build and run both versions, add a C++ compiler, CUDA toolkit, CMake 3.24+, Ninja and an NVIDIA GPU.
Replace `86` with your GPU's CUDA architecture.

```bash
python -m compiler.resident benchmarks/cdu/cdu.toml --output out/cdu \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/cdu/build/cdu-native
out/cdu/build/cdu
```

Compare the checksums before comparing times.

| Next task | Guide |
| --- | --- |
| Select routines, manage residency or compile a single Entry | [Compiler](compiler/README.md) |
| Write a TOML description with source pins, selections, edits and builds | [Application format](compiler/resident/application.py) |
| Run CDU, ELMM or PolyBench/Fortran | [Benchmarks](benchmarks/README.md) |
| Compare ELMM on a GPU node with Slurm or containers | [GPU experiments](containers/README.md) |

## Development setup

After [setup](#setup), enable the hooks in this checkout and run the checks you need.

```bash
git config core.hooksPath scripts
scripts/pre-commit
python -m pytest -n auto -p scripts.ftc_pre_push_report
```

Pre-commit checks formatting, lint, [glossary](GLOSSARY.md) and [coding standards](CODING_STANDARDS.md).
Pre-push tests committed revisions. You can keep editing while it runs.
Post-merge names the worktrees whose commits the merge brought in, so you can remove those you no longer use.
Read the [verification guide](docs/verification.md) for focused checks, type checking,
hook logs and skipped tests. Check the CUDA skip count before assuming a passing run exercised the GPU.
