# Compare native and GPU runs of ELMM

Run from the repository root. Start with a two-step smoke test on an allocated GPU worker.
Use a full case for performance measurements. Keep the **output and work directories together**.
Each run needs fresh paths, and its report refers to the work tree.

| Task | Start here |
| --- | --- |
| Preview a job without submitting it | `./run_on_node.sh hopper01 --dry-run` |
| Run on an allocated Linux host | [Native tools](#run-natively) |
| Submit a job | [Slurm](#on-the-mff-clusters) or [Apptainer](#run-with-apptainer-on-slurm) |
| Reuse source trees | [Dependencies](#prepare-dependencies) |
| Check a result | [Validation](#validation), [timing](#timing-and-profiling) or [plotting](#plot-a-saved-report) |

## Resident comparison

The runner builds `ELMM-native` (Fortran/OpenMP with CPU PoisFFT/FFTW) and `ELMM`
(resident CUDA with the device Poisson solver) from the same application sources.
Choose a [description](../benchmarks/README.md#elmm) with `--elmm master` (default),
`--elmm dev` or `--elmm cut-cells`.

| `--case` | Input | Advection order | End time |
| --- | --- | ---: | ---: |
| `channel-simple` (default) | [Local channel](cases/channel-simple/), [origin](cases/channel-simple/origin.json) | 2 | 0.5 |
| `channel` | Pinned ELMM `examples/channel` | 4 | 50 |
| `sphere` (default for, and requires, `--elmm cut-cells`) | [Momentum cut cells](cases/sphere/README.md) | 2 | 20 |

### Run natively

Use Linux with a visible NVIDIA GPU, compatible driver and toolkit, GNU Fortran 15,
a CUDA-compatible C++ compiler, FFTW (single, double and OpenMP), BLAS and LAPACK.
The worker needs Python 3.12+ with `venv` and `pip`. Missing packages, including CMake 4+ and Ninja,
install in a private environment and may need network access.

```bash
export PYTHON="$PWD/.venv/bin/python"
OUTPUT_DIR="$PWD/results/resident-smoke" WORK_DIR="$PWD/results/resident-smoke/work" \
    ./containers/entrypoint.sh resident --steps 2 --repeats 1 --warmups 0
```

Omit `--steps` to run to the configured end. Use `./containers/entrypoint.sh resident --help`
or `./run_on_node.sh --help` for all options.

| To change | Options |
| --- | --- |
| Input | `--config DIR` or individual overrides `--grid`, `--domain-size`, `--end-time`, `--cfl`, `--advection`, `--re` |
| Precision and math | `--precision dp` (default) or `sp`, optional [`--fast-fp`](#the-native-control) |
| Toolchain | `--fortran`, `--cuda-host`, `--nvcc`, `--arch auto` |
| Device for a direct run | `--gpu` with a visible CUDA ordinal or UUID |
| Parallelism | `--threads` starts both runs with the same team (default 4). `--gpu-threads` sets the team during residency (default 1). `--jobs` controls compilation. |
| Device budget | `--gpu-budget 16G` or a byte count with optional K, M or G. Defaults to free memory less a reserve. |
| Measurement | `--warmups 1 --repeats 7` by default. Use `--timeout` and `--build-timeout` to cap wall time. |

GPU runs ignore inherited runtime switches. Repeat `--gpu-env FORT_NAME=VALUE` to set them for
diagnostics, timing and profiling. The report lists them under `gpu_environment`.
The runner controls tracing, thread count and budget separately.

- `FORT_SCOPE_CUDA_GRAPHS=0` launches queued kernels individually.
- `FORT_SCOPE_GRAPH_QUEUE=0` launches each kernel immediately.
- `FORT_SCOPE_GRAPH_QUEUE_WORK=N` sets the queue's device-thread threshold.

### Prepare dependencies

By default, the runner uses the chosen TOML file's `[inputs]` to fetch ELMM, PoisFFT,
VkFFT and the Poisson solver. The source cache (`--cache DIR` or `CACHE_ROOT`) must be visible to workers.
Slurm defaults to `WORKSPACE/.cache`. With Git and Python 3.11+ the submission host prefetches inputs.
Workers fetch missing revisions. To populate the cache on a host with network access, run

```bash
python3 containers/source_cache.py --cache .cache benchmarks/elmm/master.toml elmm PoisFFT VkFFT solver
```

Use `dev.toml` or `cut-cells.toml` for those runs. Pinned commits download once.
Branch and tag pins refresh on each run, falling back to the last cached commit with a warning
if upstream is unavailable. Jobs share the cache through file locks. Apptainer mounts it
writable at `/cache`. Native jobs reuse Python environments and pip downloads there.

**Optional local checkouts.** Use `--deps "$DEPS_ROOT"` with `run_on_node.sh`.
For a direct run, export `DEPS_ROOT` or specify `--app-root` and `--vkfft`. Create independent clean checkouts
at the description's revisions or descendants. This example reads the pins directly.

```bash
export DEPS_ROOT="/work/$USER/elmm-deps"
python3 - <<'PY'
import os, subprocess, tomllib
from pathlib import Path

root = Path(os.environ["DEPS_ROOT"])
root.mkdir(parents=True, exist_ok=True)
pins = tomllib.loads(Path("benchmarks/elmm/master.toml").read_text())["inputs"]
for name in ("elmm", "PoisFFT", "VkFFT"):
    pin = pins[name]
    subprocess.run(["git", "clone", pin["url"], root / name], check=True)
    subprocess.run(["git", "-C", root / name, "checkout", "--detach", pin["revision"]], check=True)
PY
```

`--solver DIR` or `SOLVER_ROOT` selects a separate solver checkout. Keep Git history for
the ancestry check. The runner snapshots and hashes local solver edits.

## On the MFF clusters

Check `sinfo` and the [cluster guide](https://gitlab.mff.cuni.cz/mff/hpc/clusters) for availability.
`hopper01` defaults to `gpu-ffa-gpulab` and `bw01` to `ffa-gpulab`. Other nodes require
`--partition`. Use `--account` as needed.

```bash
./run_on_node.sh hopper01 --dry-run
./run_on_node.sh hopper01 --steps 2 --repeats 1 --warmups 0
./run_on_node.sh -p gpu-short -A kdss --case channel bw01
./run_on_node.sh hopper01 --jobs 16 --cpus 16 --mem 64G
```

The launcher prints paths, then a job ID and monitoring commands. It runs only on an allocated worker.
By default it waits and propagates job failure. Use `--no-wait` to submit and return, or
`--interactive` for `srun`. Put resource and path options before `--` and extra resident arguments after it.

- **Resources.** Defaults are 8 CPUs, 32G, one GPU and 90 minutes (two hours for natural `channel`).
  Site `SBATCH_*` settings can override these. `--cpus all --threads all` uses all requested cores.
  Build jobs default to the CPU request, capped at the allocation unless explicitly set.
- **Storage.** Results default to `results/runs/` and work to `OUTPUT_DIR/work`.
  Use `--work-dir` for scratch. On Chimera, `$TMPDIR` counts against job memory.
  Prefer `/scratch/tmp` for large builds. You manage scratch cleanup.
- **Runtime.** `--runtime auto` uses an available Apptainer/Singularity image, otherwise native tools.
  Select `native` or `apptainer` to require one. The launcher never builds images implicitly.
- **Tools.** Check `modules.log` for worker module loads. Native jobs prefer `gfortran-15`.
  Set `FC` or `PYTHON` to select alternatives. `PLOT_PYTHON` can select a separate
  Python 3.9+ with NumPy and Matplotlib. Container runs use their bundled interpreter.

### Run with Apptainer on Slurm

Build on a worker with fakeroot configured or use an existing image.
The job mounts the workspace and supplied dependency and solver checkouts read-only.

```bash
./containers/build-apptainer.sh --fakeroot -o /work/$USER/fortran-resident.sif

./run_on_node.sh hopper01 \
    --runtime apptainer --sif /work/$USER/fortran-resident.sif \
    --time 02:00:00 --output-dir /work/$USER/resident-smoke \
    --work-dir /scratch/tmp/$USER-resident-smoke \
    --steps 2 --repeats 1 --warmups 0
```

## Validation

Read `OUTPUT_DIR/resident/report.json` and `build.log`. Paths in container reports refer to mount points.
Diagnostics compare full fields and outputs for a native reference, a native repeat and a traced resident run.
Timed samples compare outputs against the same reference.

| Case | Required agreement |
| --- | --- |
| Unmodified `channel`, double precision, no step cap or configuration override | Finish at the time limit with the reference step count. Retain all 20 fields and 114 outputs. Relative L2 error ≤ 1% per field and output component. For zero references use maximum absolute error ≤ `1e-6`. |
| Other cases, including capped and custom runs | Pointwise checks on full fields, bounds and final or available averaged VTK output |

The 1% rule still requires exact bounds, layouts, coordinates, labels and inventories.
Time columns use `atol=1e-6` and `rtol=1e-5`. The report retains stricter pointwise results even
when they fail. The natural channel has a one-hour per-process timeout by default.

The traced run has two further checks in [the report](resident_comparison.py).
`gpu_activity` requires GPU launches for `subgrid::sgs_sigma_uniform` and `dynamics::convection`
and rejects generated CPU events. `residency` requires at least one external
commit per step on average, at most `max(2, steps // 4)` epochs, and at most
`2 × distinct downloaded fields + steps` field downloads. Downloads at least half the largest
allocation count. These totals can reveal repeated host transfers. They cannot identify the solver for each step.

To inspect existing dumps with the pointwise rule, use the experiment environment or its image.
Neither command needs a GPU.

```sh
python3 containers/resident_comparison.py --inspect-diagnostics OUTPUT_DIR/resident/diagnostics
```

```sh
OUTPUT_DIR=/path/to/run WORKSPACE_ROOT="$PWD" GPU_DEVICES=none \
    ./containers/run-apptainer.sh resident --inspect-diagnostics /output/resident/diagnostics
```

### Timing and profiling

Timed runs alternate native and GPU order without tracing and validate against the reference.
Diagnostics and timings use separate kernel caches. Zero warmups include first-use compilation in the first sample.
External load and CPU FFTW plan counts are uncontrolled. Treat capped runs as smoke tests.

- `speedup` compares complete processes. `loop_speedup` isolates the time loop.
  `phases` reports initialization, loop and finalization samples and medians.
  Finalization includes output and GPU downloads. Remaining wall time appears as process overhead.
- `--nsys` adds an isolated profile after timing. `--nsys-steps N` limits that profile.
  Look under `resident/nsys/` for `resident.nsys-rep` and text and CSV summaries.
  Trace graph nodes to see individual kernels. CUDA API time in `cudaMemcpyAsync` can include
  waiting for queued kernels. A failed profile is recorded independently of comparison success.

### Source basis

Keep the source receipts, configuration, commands, binaries and toolchain details with the report.
The comparison uses the current workspace compiler and description. It builds from clean application
copies under `WORK_DIR/resident/application-basis`. To prepare these separately, run

```bash
.venv/bin/python containers/application_basis.py \
    --upstream-root "$DEPS_ROOT" --output out/applications
```

See `out/applications-preparation.json` for the commands in this example. Reuse validates the checkouts.
Dirty or incompatible application sources are rejected and left untouched.

### The native control

Both builds serialize the reference pressure sum for repeatability. The device may use a different
fixed summation order. The initial state depends on the thread count, so both modes start with the same team.

| Setting | Effect |
| --- | --- |
| Default | Strict math, `-O3` and no contraction for the native control |
| `--fast-fp` | Native release options from `[build.native]`, GPU contraction and fast division and square root |
| OpenMP | `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `OMP_DYNAMIC=FALSE`. Natural `channel` uses `OMP_SCHEDULE=static` for repeatability. Other runs use the runtime default. |

## Build and inspect an image

```bash
./containers/build-docker.sh
./containers/build-apptainer.sh --fakeroot -o /work/$USER/fortran.sif

OUTPUT_DIR="$PWD/out-doctor" ./containers/run-docker.sh doctor
SIF_FILE=/work/$USER/fortran.sif ./containers/run-apptainer.sh doctor
```

Build on a worker. Set `CONTAINER_BUILD_TMPDIR` for Apptainer staging. The images package CUDA,
GNU Fortran, C++, FFTW, OpenBLAS, LAPACK and the Python dependencies. `--arch auto` checks the
allocated device. An incompatible target fails before the build. Confirm execution from the launch trace.

- Under Slurm use `GPU_DEVICES=GPU-UUID` for Docker or Podman. Scheduler ordinals can select the
  wrong physical device. Podman needs NVIDIA CDI. Apptainer and native runs respect CUDA visibility.
- `WORKSPACE_ROOT` and `COMPILER_ROOT` mount read-only source overrides.
  Apptainer also mounts `SOLVER_ROOT` and `DEPS_ROOT`.

## Plot a saved report

The comparison writes PNG, SVG and PDF plots under `resident/figures/`.
To redraw them without a GPU, choose a new output directory. Existing figures are preserved.

```bash
# Native: redraw the figures of one saved comparison report.
PYTHON=.venv/bin/python ./containers/reproduce_plots.sh \
    --experiment results/RUN/resident/report.json --output-dir results/RUN/replot

# Container: mount the run under /output.
OUTPUT_DIR=/work/USER/RUN ./containers/run-docker.sh reproduce-plots \
    --experiment /output/resident/report.json --output-dir /output/replot
```

## Other commands

`doctor` reports tools, GPU, CPU affinity and memory headroom. It also works without a GPU.
`./containers/entrypoint.sh test` runs the container tests. Both launchers accept commands such as `bash`.
