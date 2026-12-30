# Verifying a change

## Local verification

Run from the [repository root](../README.md#setup) with `.venv` active.
Start with the affected tests. Run pre-commit on the staged changes and
[type-check](#types) the Python projects you changed.

Use the [pre-push selection](#push-checks) for the final local test run.
A successful push hook covers that selection for the tested commit.
When working locally without pushing, apply the same table to the whole change.
Run the full suite when the table calls for it or the selection is uncertain.
For changes affecting GPU execution, run the affected CUDA tests on a device and
[check what skipped](#passed-or-skipped). CI skips tests that need a device.

| Command | Task |
| --- | --- |
| `scripts/pre-commit` | [Pre-commit checks](#coding-standards) |
| `python -m pytest compiler/tests/test_language.py` | One compiler module |
| `python -m pytest scripts/tests` | Script tests |
| `python -m pytest containers/tests` | Node runner |
| `python -m pytest -n auto -p scripts.ftc_pre_push_report` | Full suite with live failure reports. [Limit its workers](#worker-limits) on a busy machine. |
| `python -m pyright` | [Compiler and test types](#types) |
| `python -m pyright --project pyright-scripts.json` | [Script types](#types) |
| `python scripts/check_rebase.py <old-tip>` | [Rebased branch](#rebases) |
| `python scripts/check_open_prs.py` | [Files shared with open pull requests](#open-pull-requests) |

For external inputs, see [PolyBench](#supplying-inputs), [ELMM tests](#optional-elmm-test)
and [ELMM comparisons](#elmm-preparation-versus-builds).

### When you need the full suite

Use these steps if the [selection table](#push-checks) calls for the full suite on your whole change or you can't tell.
Other changes need only their selected tests.

1. **Edit** — Run affected tests and [type checks](#types) until the change is ready.
2. **Push** — Commit, push and wait for the hook instead of starting your own full run. It ignores uncommitted edits.
3. **Read the log** — The `testing` line in the [push log](#push-checks) names any subset. Test counts don't show it.
   Note the commit, which should match `git rev-parse HEAD`. The next push clears the log.
4. **Fill any gap** — If the table asks for your own run, commit everything and run the [full suite](#local-verification).
   It tests your working files, so don't edit meanwhile. [Limit its workers](#worker-limits) on a busy machine.
5. **Compare ELMM** — To see the effect on ELMM, [compare both precisions](#compare-both-precisions).

| Situation | Next step |
| --- | --- |
| Full run passed (`testing <commit>.`) | One is enough. Check [CUDA coverage and skips](#passed-or-skipped) separately. |
| Full run failed or was interrupted | Fix any failure, then push or run it again. |
| Push ran a subset (`testing <commit> with … only.`) or nothing (`skipping its tests`) | Do your own run unless an earlier one still counts. |
| No push planned | Do your own run unless an earlier one still counts. |
| Edited, rebased or merged after a full run | If it no longer counts, use a full push check or your own run. |

A passing full run still counts if `git diff --name-status <tested-commit> HEAD` lists no [tested path](#push-checks).

### Worker limits

Other sessions and push hooks often test on the same machine.
Run one pytest at a time per session, subagents included, and limit its workers.

```bash
python -m pytest -n auto --maxprocesses=3 compiler/tests
```

`-n auto` alone starts one worker per CPU, however busy the machine is.
The [push hook](#push-checks) works out a limit for its own runs. For a direct run, use the lower of the same two numbers.

| Limit | Workers |
| --- | --- |
| CPU | `nproc` minus the higher of the 1- and 5-minute load averages in `uptime`, but at least a quarter of the CPUs |
| Memory | Available MB in `free -m` divided by 1,500, but at least one |

For example, 12 CPUs at load 49 with 7,000 MB available allow 3 workers by CPU and 4 by memory, so use 3.

## Pairwise tests

Use [PairwiseCases](../compiler/tests/pairwise_support.py) when many forms of
one input should behave alike. Define a `NamedTuple` with one hashable field
per choice. Keep expected results separate from those fields.

1. Pass every valid row as `valid`. Filter out illegal combinations here.
   Pass an ordered table of common cases as `defaults` and name the family's
   environment variable with `exhaustive_env`.
2. Call `cases.assert_coverage(required=regressions)` in a test. It checks
   that defaults include every pair found in valid rows and retain each
   required regression. Add rows when the test names uncovered pairs.
3. Parametrize tests with `cases.select()`. For expensive checks, use
   `cases.select(sample=representatives)` with a subset of defaults.
   Setting the variable to `1` expands both selections to all valid rows.

See the [small declaration example](../compiler/tests/test_pairwise_support.py)
and the [callback tests](../compiler/tests/test_resident_components.py).

## Component callbacks

The default callback tests keep six whole-array regressions and cover every
pair across four choices in ten cases. These vary the component type spec,
call syntax, whole array or full section, and direct or associated reference.
Each case goes through preparation and GNU Fortran. Four also compare native
and resident output and check launch counts with the launch queue on and off.

Run all 24 combinations, including CUDA, with the following command.
Append `-m 'not cuda'` for preparation and native tests only.

```sh
FORT_TEST_CALLBACK_EXHAUSTIVE=1 python -m pytest -k callback_keywords \
  compiler/tests/test_resident_components.py \
  compiler/tests/test_resident_host_writes_cuda.py
```

## Later reads

These tests check that later statements read what a Nest leaves in a scalar or a private array.
They vary the path to the read, the assignments on the way and the kind of Nest.
By default, each kind takes each path once. GNU Fortran runs every case as written and as prepared,
with the extracted source of each Entry in place of its CUDA code. No GPU required.

Run all combinations with the following command.

```sh
FORT_TEST_LATER_READS_EXHAUSTIVE=1 python -m pytest -n 2 \
  compiler/tests/test_resident_later_read_pairs.py
```

## Push checks

[Enable hooks](../README.md#development-setup) once per checkout.
[Pre-push](../scripts/pre-push) checks [standards](#coding-standards) on every commit the push adds. Remote's `main` branch needs to be present.
Tests run on each pushed tip in a temporary directory. You can keep editing.

| Changes in tested paths | Pytest selection |
| --- | --- |
| None | Skip |
| `scripts/` only | `scripts/tests` |
| Direct `compiler/tests/test_*.py` modules only | Changed modules and their direct and transitive test importers |
| Both groups | Combine selections |
| Other changes under `compiler/`, `benchmarks/` or `containers/`, or to `run_on_node.sh` or `pyproject.toml` | Full suite |

Deleting an unimported test alone selects nothing. Missing bases or ambiguous imports can force a full run.
The hook compares a new branch with the commit where it left `main`, and an existing one with its commit on the remote.
A later push can therefore select fewer tests than the whole branch needs.

Watch progress, worker limits and the 20 slowest test phases (`--durations=20`).
The hook prints each failing test's ID as it fails, including the phase for setup and teardown errors.
Add `-p scripts.ftc_pre_push_report` to a direct pytest run for the same live output.

```bash
tail -f "$(git rev-parse --git-path pre-push.log)"
```

Run this in the worktree you push from. Each has its own log.
Every push clears it first, even when everything is up to date.

- **Workers** scale with CPU load and available memory (1,500 MB per worker, minimum one).
  Set `PYTEST_XDIST_AUTO_NUM_WORKERS=4` to override both limits.
- **Open pull requests** that share files with a pushed branch are [named first](#open-pull-requests).
  This never stops the push.
- `--no-verify` skips local hooks for one commit or push. Avoid it for routine work.
- **[CI](../.github/workflows/hooks.yml)** runs both hooks on PRs and pushes to `main`.
  The test jobs use GNU Fortran 15 by default and check array binding with versions 11 through 16.
  They compile CUDA and run host-mode tests. Tests that need a GPU skip on these runners.

## Coding standards

`scripts/pre-commit` runs all four checks. See [rules and examples](../CODING_STANDARDS.md).

| Command | Check |
| --- | --- |
| `python -m ruff check .` | Lint |
| `python -m ruff format --check .` | Formatting |
| `python scripts/check_glossary.py GLOSSARY.md` | Glossary |
| `python scripts/check_standards.py` | All standards violations in staged files |

[The standards checker](../scripts/check_standards.py) reports every violation in staged files,
including on lines you did not change. The options below check other files instead.
When the glossary's terms or _Avoid_ words change, it also checks glossary terms in all other compiler modules.

- `compiler/` — Comment and docstring length, one sentence per comment line, positional fparser reads,
  multiline Fortran and glossary terms.
- `scripts/` — Comment and docstring length, one sentence per comment line.
- Tests in both trees and `containers/tests/` — No articles (`a`, `an` or `the`) in test names.
- `compiler/tests/` and `containers/tests/` — No `next(...)` or `[0]` on a
  [directory listing](../CODING_STANDARDS.md#directory-listing-order), including through `list(...)`.

| Setting or option | Scope |
| --- | --- |
| `STANDARDS_BASE=REV` or `--base REV` | Override the default staged comparison against `HEAD` |
| `--all` | All tracked and non-ignored Python modules in scope |
| `--base REV --commit TIP` | Files that differ between `REV` and `TIP`, using the checkout's checker and `TIP`'s glossary |
| `--summary` | Counts by rule and distinct files |

## Types

Both checks use the pinned Pyright and dependencies in `.venv`.
The [development setup](../README.md#setup) includes them.
For type checks alone, use Python 3.14.11 as in CI and run
`python -m pip install --group typing` in the active environment.

| Scope | CI |
| --- | --- |
| [Compiler and its tests](../pyproject.toml) | PRs |
| [Scripts and their tests](../pyright-scripts.json) | PRs and pushes to `main` |

Run `python -m pyright` even when only the [fparser stubs](../typings/fparser-stubs/README.md)
change. It checks the full compiler and its tests against the current stubs.

Pyright flags reads of `.parent` on typed fparser nodes and allows writes.
Use [syntax parent readers](../CODING_STANDARDS.md#names-over-positions) even where Pyright cannot check
a read, such as `getattr(node, "parent")` or access through `Any`.

Pylance uses the same rule. Local hooks check positional fparser reads only.

## Rebases

[Check for edits lost from merge commits](../scripts/check_rebase.py).
Differences between `HEAD` and a plain merge of the old tip and `main` are informational.
A push replacing commits runs the check as a warning.

| Option | Use |
| --- | --- |
| `--base <parent>` | Compare a stacked branch against its parent |
| `--each` | Run pre-commit and changed tests on each rebased commit. |

### Exit codes for standards and rebases

| Exit | Meaning |
| --- | --- |
| `0` | Clean |
| `1` | Findings or failed tests |
| `2` | Incomplete check |

## Open pull requests

[Find open pull requests](../scripts/check_open_prs.py) that change the same files as you, drafts included.
It needs [`gh`](https://cli.github.com) and a login (`gh auth login`).

| Command | When |
| --- | --- |
| `python scripts/check_open_prs.py compiler/frontend scripts/pre-push` | Before starting work on a branch, with the files or folders you plan to change |
| `python scripts/check_open_prs.py` | Before a long test run, to compare the current branch's commits |

Pre-push runs it for each pushed branch.

```text
overlap: 2 of 3 open pull requests into main share files
#12 (draft) Rename tests
    https://github.com/mntjams/ftc/pull/12
    shares compiler/tests/test_language.py, scripts/pre-push
    conflicts in: compiler/tests/test_language.py
#15 Time each push
    https://github.com/mntjams/ftc/pull/15
    shares scripts/pre-push, merges cleanly
```

| First line | Exit | Meaning |
| --- | --- | --- |
| `no overlap` | `0` | Every pull request was compared. None shares files. |
| `overlap` | `1` | Every pull request was compared. Agree on an order with the authors of those listed. |
| `unavailable` | `2` | Nothing was compared, for example without `gh`, a login or a network. |
| `incomplete` | `2` | Some pull requests were not fully compared. Others may share files too. |

- `conflicts in` lists every conflict of a merge with your branch.
  Some can come from `main` when either branch is behind it.
- `conflicts not checked` appears for planned paths and after a failed fetch.
- A renamed file counts under its old and new path.

| Option | Default |
| --- | --- |
| `--base release` | Base of the branch's own open pull request, or `main` |
| `--branch my-branch` | Name of the current branch, whose own pull request is left out. Pass the remote's name if it differs. |
| `--tip my-branch` | `HEAD` |
| `--remote upstream` | Remote chosen by `gh repo set-default`, or `origin` |
| `--timeout 20` | 60 seconds for all network calls together |

## Supplying inputs

PolyBench tests download the [pinned archive](../benchmarks/README.md#polybenchfortran).
Without network access they skip unless you supply a matching archive.

```bash
POLYBENCH_ARCHIVE=/path/to/polybench-fortran-1.0.tar.gz \
    python -m pytest compiler/tests/test_polybench.py -n auto
```

### Optional ELMM test

To check the `[[assume]]` routines in [master.toml](../benchmarks/elmm/master.toml),
prepare the pinned ELMM revision with `--prepare-only --output out/elmm`.

```bash
export ELMM_CONFIGURED="$PWD/out/elmm/resident/configured"
python -m pytest compiler/tests/test_resident_change_summaries.py::test_elmm_assumed_routines_have_known_summaries
```

- Use an absolute path to the preprocessed `*.f90` files so pre-push can find them.
  Sources preprocessed with `PAR` also work.
- `unset ELMM_CONFIGURED` skips this test again.

## ELMM: preparation versus builds

Compare two committed revisions with GNU Fortran and the [pinned checkouts or descendants](../containers/README.md#prepare-dependencies).
Each revision uses its own compiler and description. No GPU required.

```bash
python scripts/check_elmm.py --base main \
    --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

| Override | Default |
| --- | --- |
| `--head my-branch` | `HEAD` |
| `--description benchmarks/elmm/dev.toml` | `benchmarks/elmm/master.toml` |
| `--variant sp` | `dp` |
| `--jobs 4` | 2 |
| `--fortran gfortran-15` | `gfortran` |
| `--report out/comparison` | New temporary directory |

| Exit | Result |
| --- | --- |
| `0` | Same Entries, no regression. Generated code [can still differ](#generated-files). |
| `1` | Worse yield |
| `2` | Changed Entries without regression |
| `3` | Comparison failed |

Both this check and `python -m compiler.resident --compare` list moved Entries separately.
A move alone leaves the exit status at `0`.
The comparisons pair equal numbers of identical Entry nests in source order within each Routine key.
If source text is missing for a Routine, they use its line ranges.
An unresolved removal keeps the Routine’s full sequential loop count in the comparison.
Otherwise, loops in added Entries appear as costs beside those Entries.

### Compare both precisions

Look up both commits once so that `dp` and `sp` compare the same code even if a branch moves.

```bash
base=$(git merge-base origin/main HEAD)
head=$(git rev-parse HEAD)
for variant in dp sp; do
    status=0
    python scripts/check_elmm.py --base "$base" --head "$head" --variant "$variant" \
        --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
        --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver || status=$?
    echo "$variant exited $status"
done
```

Between runs, keep `XDG_CACHE_HOME` unchanged to [reuse preparations](#shared-runs-and-cache).

### Check source Nests

For ELMM `ddb426f`, the [diffusion expectations](elmm-diffusion.toml) cover both colours in each precision.
Six momentum Nests compute `work` without a reduction. Six momentum updates and four scalar updates
each split into a reduction and an update. All parts must map `i`, `j` and `k`.

From the repository root, run the [loop for both precisions](#compare-both-precisions) with `base=0967eee3`
and `head=e35b8888`. Add `--expectations docs/elmm-diffusion.toml` to its command.

All 16 checks should pass on this head while the comparison still exits `1`.
Momentum goes from six sequential source loops to 18 internal loops in the generated reductions.
Each new reduction has two paths over source points and one loop combining partial results.
An update may share an Entry with the next `work` Nest. Each has its own schedule.

With `--expectations`, the command also lists removed and added refusals with their reasons.
The head checks follow the ordinary comparison.

| Exit | With expectations |
| --- | --- |
| `0`, `1`, `2` | All expectations passed. The usual comparison status applies. |
| `3` | Invalid expectations file or comparison failed. |
| `4` | At least one expectation failed. The report still shows any worse yield. |

To check another revision, copy the TOML file and select the head's Routines and Nests.
Use one table per lower-case Routine key, with a unique source file name and a nonempty `nests` list.
Each row gives the following fields.

- **`line`** — Original line of the outer `DO` of the point Nest, such as `do k` inside the strips.
- **`update`** — Original line of a single-line assignment inside that Nest that survives preparation unchanged.
  The checker pairs repeated assignments in file order, including those on the host. The counts must agree.
- **`mapped`** — Expected set of lower-case loop names. Schedule order can differ.
- **`reduction`** — Lower-case name of the scalar. Omit it for a whole Nest.
  When present, both parts must compile and map the requested loops after the split.

Use free-form counted loops with `end do`. A whole Nest must retain its statements, though strip joining can change loop bounds.
The checker needs one Parallel region per Nest in an Entry.
For both reduction paths, it checks the slot limits, strides, iteration count and how each slot computes the source indices.
A launch over partial results alone cannot satisfy the check. Missing or ambiguous evidence fails the Nest.

### Generated files

For exits `0`, `1` and `2`, the report counts and lists the generated files that differ.
A refactoring kept the generated code only if the report shows `0 changed` and `0 only in` for both sides.
The exit status does not depend on these counts.

```text
Generated files: 9 compared, 1 changed, 0 only in base main, 0 only in HEAD
Generated files changed (1):
  resident/entries/5caa9937d2b7f2f3/shared_entry.cu (tiny::scale, lines 13-15)
```

- **Compared** — Every `.f90`, `.cu` and `.hpp` file under both `preparation/` folders, including copied inputs
  with these suffixes. Other files, such as C sources, JSON records and build options, are not compared.
  Neither is the separately built [runtime library](../compiler/runtime/), except the headers that each
  `runtime.hpp` contains.
- **Ignored in texts** — The path of the folder that holds `export/` and `preparation/`, also in expansions of `__FILE__`.
  Hashes that the compiler writes in names, paths, trace records and the numerical build contract.
  Graph IDs passed to `fort_scope_graph_enqueue_v1` and `fort_scope_graph_enqueue_members_v1`.
- **Changed** — Any other difference, including a call that names another Entry than before.
- **Paths** — Relative to `preparation/`, with the Routine and lines of an Entry that the compiler kept.
  `old -> new` shows both sides when any of these differ.
- **Pairing**
  - Copies of a source pair by the path of that source.
  - Entries pair by the hash in their path. When it differs, they pair by their Routine and lines
    if the source that these lines refer to is the same on both sides.
  - If that source differs, Entries of a Routine pair by equal source text of their Nests or equal code, in source order,
    and then by their lines.
    The report can then name the wrong one of several Entries with the same Nests or code,
    or pair a new Entry with a rewritten one.
  - Entries that the compiler rejected and modules of Nests without an Entry pair by their hash,
    or with each other if the text of all their files is equal.
  - Files without a partner are listed for their own side.

### Shared runs and cache

Run [the comparison command](#elmm-preparation-versus-builds) directly.
It resolves both revisions before waiting. Worktrees sharing a cache folder prepare one side at a time,
even for different revisions or when reuse is disabled.

The command names `prepare.lock` in the cache folder when it has to wait.
After waiting it checks again for a completed preparation. Cache hits and comparisons of prepared results
do not take the lock. If the lock is unavailable, the command warns and continues without it.
If only the comparison process is killed, its compiler holds the lock until it exits.

- **Report** — Inspect `export/`, `preparation/` and `preparation.log` under `base/` and `head/`.
  Treat linked files as read-only. Clearing the cache breaks report links.
- **Cache** — Worktrees share `$XDG_CACHE_HOME/ftc/check-elmm` (default `~/.cache/ftc/check-elmm`).
  Prefix the command with `XDG_CACHE_HOME="$(mktemp -d)"` for a fresh cache.
  Changing output paths can change Entry hashes through `__FILE__`.
- **Reuse** — `Reusing` names the requested commit and the one that was prepared. They can differ
  if [everything a preparation reads](#what-reuse-requires) is the same.

#### What reuse requires

| Same in both | Details |
| --- | --- |
| Committed files | All except `.github/`, `compiler/tests/`, `containers/`, `docs/`, `scripts/` and Markdown. The description's folder always counts in full. |
| Settings | Path of the description, variant and `--fortran` compiler |
| Inputs | All files in each checkout, including local edits and build products. The commit does not count. The path counts only for inputs that the compiler reads in place, without a `copy` list in the description. |
| Versions | Python, fparser and islpy |

These always force `Preparing`:

- `CPATH`, `C_INCLUDE_PATH`, `GCC_EXEC_PREFIX` or `COMPILER_PATH` is set.
- An input is an archive or lies outside a Git checkout.
- An input's checkout contains a symbolic link.

The preparation of a commit that contains a symbolic link is never reused.
If a file in the description's folder contains `..` as a folder, as in `../shared/flow.f90`,
only the same commit can be reused.
Inputs are checked against the description's revisions on every reuse.
After reuse, `preparation/application/source-inputs.json` names the checkouts that were prepared first.

### GPU builds

- [Build native and resident executables](../benchmarks/README.md#elmm) with CUDA.
- [Compare both runs on a GPU node](../containers/README.md).

## Passed or skipped

Check pytest's summary or `pre-push.log`. A passing run can skip every GPU test.

```text
pre-push: selected: 101 passed, 0 failed, 0 errored, 21 skipped
pre-push: cuda: 0 passed, 0 failed, 0 errored, 20 skipped (all 20 CUDA tests skipped)
pre-push: skips: 20 (20 CUDA) CUDA device unavailable
pre-push: skips: 1 (0 CUDA) ELMM_CONFIGURED names no sources
```

| Report | Meaning |
| --- | --- |
| `selected` | Each test once. Setup and teardown errors take precedence. |
| `cuda` | Selected GPU tests, including module marks |
| `no CUDA tests selected` | The selection included no GPU tests |
| `all 20 CUDA tests skipped` | The selection included 20 GPU tests, but none ran |
| `subtests` | Counted separately, including skips |
| `skips` | Grouped by reason, with the CUDA share in parentheses |
| `test counts unavailable` | Interrupted run, worker failure or missing report. Pytest still determines the push result. |

- `-m "not cuda"` excludes GPU tests.
- `FORT_TEST_CUDA_ARCH=sm_86` selects the target for supported builds. Execution still needs a compatible device.
