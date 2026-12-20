# Verifying a change

Run from the [repository root](../README.md#setup) with `.venv` active.
Pytest sets the import path via [pyproject.toml](../pyproject.toml), so it needs no `PYTHONPATH`.
Start with focused checks. Inspect [skipped tests](#passed-or-skipped) before judging coverage.

## Which check for which change

| Change | Command or guide |
| --- | --- |
| Any commit | `scripts/pre-commit` |
| Compiler | `python -m pytest compiler/tests/test_language.py` or the relevant test module |
| Compiler types | [`python scripts/check_pyright.py main`](#types) |
| Scripts | `python -m pytest scripts/tests` and `python -m pyright --project pyright-scripts.json` |
| Node runner | `python -m pytest containers/tests` |
| PolyBench | [Archive and tests](#supplying-inputs) |
| ELMM | [Compare preparations](#elmm-preparation-versus-builds) or [run on a GPU](../containers/README.md) |
| Rebased branch | [`python scripts/check_rebase.py <old-tip>`](#rebases) |
| Full suite | `python -m pytest -n auto` |

### Push checks

[Enable the hooks](../README.md#development-setup) once per checkout.
[Pre-push](../scripts/pre-push) checks each pushed commit against its merge base with remote `main`.
It uses the checkout's checker and Ruff settings with the commit's glossary.
Tests run against the committed tip of each pushed ref in a temporary directory.
Your working tree and index stay available.

| Changes to tested files | Tests selected |
| --- | --- |
| None | Skip pytest |
| Only `scripts/` | `scripts/tests` |
| Only direct `compiler/tests/test_*.py` modules | Changed modules and direct or transitive test importers |
| Both groups above | Combine selections in one run |
| Other changes in `compiler/`, `benchmarks/`, `containers/`, `run_on_node.sh` or `pyproject.toml` | Full suite |

Removing an unimported test alone selects nothing. Missing bases, unreadable modules,
package star imports or imports by non-test modules can force a full run.

Watch worker limits, elapsed time and the 20 slowest test phases (`--durations=20`) in the hook log.

```bash
tail -f "$(git rev-parse --git-path pre-push.log)"
```

The CPU limit subtracts the higher one- or five-minute load average rounded up, retaining at least
a quarter of CPUs rounded down. Memory limits workers to one per 1,500 MB available. At least one runs.
Missing load data uses the CPU count. Missing memory data removes the memory cap.
`PYTEST_XDIST_AUTO_NUM_WORKERS=4 git push` overrides both. Git's `--no-verify` bypasses local hooks for
a single commit or push, so avoid it for routine work.

## Coding standards

[Pre-commit](../scripts/pre-commit) runs these checks. See [coding standards](../CODING_STANDARDS.md)
for the rules and examples.

```bash
python -m ruff check .
python -m ruff format --check .
python scripts/check_glossary.py GLOSSARY.md
python scripts/check_standards.py
```

`check_standards.py` enforces the 80-column limit for comments and docstrings under
`compiler/` and `scripts/`. It supplements Ruff W505 for cases such as trailing comments.
Compiler checks cover fparser field and parent access, multiline Fortran construction and
[glossary terms](../CODING_STANDARDS.md#glossary-terms). Test names under `compiler/`, `scripts/`
and `containers/` count once if they contain an article (`a`, `an` or `the`) as a whole word.

| `python scripts/check_standards.py` options | Scope |
| --- | --- |
| None | New findings in staged modules against `HEAD` or `STANDARDS_BASE` |
| `--all` | All findings in tracked and non-ignored working files |
| `--base REV --commit TIP` | New findings in committed modules, using the checked-out tool and the tip's glossary |
| `--summary` | Counts by rule and total distinct files, instead of individual locations |

Moving an existing finding within a module does not count as a new violation.
Exit codes are 0 for clean, 1 for findings and 2 for incomplete checks (including invalid UTF-8 or syntax).

## Types

- **Compiler.** `python scripts/check_pyright.py main` checks changed modules and their direct importers
  against the merge base with a fetched revision. Use `--exact` for the base itself.
  Existing errors in the same module may move. Exit 1 means new errors, 2 means comparison failed.
  See [settings](../pyproject.toml) and [fparser stubs](../typings/fparser-stubs/README.md).
- **Scripts.** `python -m pyright --project pyright-scripts.json` checks every script and test.
  The [project](../pyright-scripts.json) uses `.venv` and adds `scripts/` to the import path.
- **CI.** Pull requests run both checks. Pushes to `main` run the scripts check.

## Rebases

`python scripts/check_rebase.py <old-tip>` looks for dropped merge edits and compares `HEAD` with a
plain merge of the old tip and `main`. For stacked branches set `--base <parent>`.
`--each` runs pre-commit checks and changed test modules on each rebased commit.
Exit 1 indicates a missing edit or failed check, 2 means the check could not run.
When a push replaces commits, the hook runs the comparison without `--each` as a warning.

## Supplying inputs

Keep local paths in your shell. PolyBench tests download the archive unless you supply it.

```bash
POLYBENCH_ARCHIVE=/path/to/polybench-fortran-1.0.tar.gz python -m pytest compiler/tests/test_polybench.py -n auto
```

The archive must match the [pinned SHA-256](../benchmarks/polybench/describe.py).
Tests skip if neither the archive nor the network is available.

Supply the [ELMM checkouts](../containers/README.md#prepare-dependencies) with one
`--input NAME=PATH` per source tree. Use the pinned revisions or their descendants.

### Optional ELMM test

`test_elmm_assumed_routines_have_known_summaries` checks the routines listed under `[[assume]]` in
[`benchmarks/elmm/master.toml`](../benchmarks/elmm/master.toml).
Use ELMM at the revision pinned in `[inputs.elmm]` in that file.
Set `ELMM_CONFIGURED` to the absolute path of the directory containing the preprocessed `*.f90` files.
The test reads files directly in that directory. It can take several minutes.

A [preparation](#elmm-preparation-versus-builds) with `--prepare-only` is enough.
For example, if you prepared `benchmarks/elmm/master.toml` with `--output out/elmm`, run

```bash
export ELMM_CONFIGURED="$PWD/out/elmm/resident/configured"
python -m pytest compiler/tests/test_resident_change_summaries.py::test_elmm_assumed_routines_have_known_summaries
```

The parallel build's sources preprocessed with `PAR` also work.
Exporting the absolute path lets the pre-push hook find the same files from its temporary checkout.
Run `unset ELMM_CONFIGURED` to skip this test again.

## ELMM: preparation versus builds

Compare the resident sources from two revisions with GNU Fortran and the inputs. This needs no GPU.

```bash
python scripts/check_elmm.py --base main \
    --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

Each side uses its own committed compiler and description. Local compiler edits are excluded.

| Option | Default | Example override |
| --- | --- | --- |
| `--head` | `HEAD` | `--head my-branch` |
| `--description` | `benchmarks/elmm/master.toml` | `--description benchmarks/elmm/dev.toml` |
| `--variant` | `dp` | `--variant sp` |
| `--jobs` | 2 | `--jobs 4` |
| `--fortran` | `gfortran` | `--fortran gfortran-15` |

The head's compiler checks the inputs before either side runs, even on a cache hit, and compares the results.

| Exit | Result |
| --- | --- |
| 0 | Same Entries, no regression |
| 1 | Worse yield |
| 2 | Changed Entries without regression |
| 3 | Comparison failed |

### Shared runs and cache

When queuing behind a shared lock, resolve the head **before waiting**.
The shell expands `$(git rev-parse HEAD)` before it starts `flock`. A branch name passed to the gate can still move while it waits.
To pin the base as well, pass `--base "$(git rev-parse main)"`.

```bash
flock "$lock" python scripts/check_elmm.py --base main --head "$(git rev-parse HEAD)" \
    --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

The gate prints `Preparing` or `Reusing` for each side.
Under the printed report folder (or a new folder given by `--report`), `base/` and `head/` each contain an `export/`, a `preparation/` and a `preparation.log`.
Links in the report point to the original files in the cache. Keep them in place and treat them as read-only.
Two ELMM sources use `__FILE__`, so changing the output path can change entry hashes.

Preparations live in `$XDG_CACHE_HOME/ftc/check-elmm` (default `~/.cache/ftc/check-elmm`), shared across worktrees.
Reuse requires the same compiler commit, description path, variant, preprocessor and input checkouts.
The gate checks each checkout's actual commit and file contents, including local edits.
Each side rechecks the inputs it needs, including any requirement for a clean checkout.
The gate prepares in the report when it cannot identify an input or create a cache entry.
It also skips reuse when `CPATH`, `GCC_EXEC_PREFIX` or `COMPILER_PATH` can supply extra headers or tools.
Only successful, readable preparations qualify, and the gate checks their contents again before reuse.
Deleting a report leaves cached files in place. Clearing the cache breaks links from existing reports.
To run with an empty cache, prefix the command with `XDG_CACHE_HOME="$(mktemp -d)"`.

### GPU builds

[Build both executables](../benchmarks/README.md#elmm) with the CUDA tools or
[compare runs on a node](../containers/README.md). Use `--prepare-only` to skip compilation.

## Passed or skipped

Check the skip reasons at the end of pytest. Pre-push groups them by reason in the console
and `pre-push.log`, including on failed runs.

```text
pre-push: selected: 101 passed, 0 failed, 0 errored, 21 skipped
pre-push: cuda: 0 passed, 0 failed, 0 errored, 20 skipped (all 20 CUDA tests skipped)
pre-push: subtests: 3 passed, 0 failed, 0 errored, 0 skipped
pre-push: skips: 1 (0 CUDA) ELMM_CONFIGURED not set
pre-push: skips: 20 (20 CUDA) missing nvcc
pre-push: 0123456789abcdef0123456789abcdef01234567 elapsed 24s.
```

Here **all 20 CUDA tests skipped**. If the selection excludes them, the report says
`no CUDA tests selected`. Use `-m "not cuda"` to exclude them deliberately.

- `selected` counts each test once. Setup and teardown errors take precedence.
- `cuda` includes module marks. Skip counts show the CUDA share in parentheses.
- Subtests count separately, even when they share a skip reason with tests.
- `test counts unavailable` can mean interruption, worker failure or a missing report.
  Pytest's exit status still determines whether the push proceeds.

Check for a missing compiler (GNU Fortran, C++ or `nvcc`), CUDA device or PolyBench archive.

GitHub runs both hooks on every pull request and every push to `main` ([`.github/workflows/hooks.yml`](../.github/workflows/hooks.yml)).
Its runners have no GPU, so the tests marked `cuda` skip there.

Some tests accept `FORT_TEST_CUDA_ARCH=sm_86` to select a build architecture. Execution still needs a compatible device.
