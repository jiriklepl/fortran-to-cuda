# Comparing ELMM preparations

Before merging a change to the compiler, check that ELMM keeps its GPU coverage and gains no transfers.
You need GNU Fortran but no GPU.

```bash
python scripts/check_elmm.py --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

This prepares [master.toml](../benchmarks/elmm/master.toml) in double precision with the compiler of `HEAD`
and compares it with the commit where your branch left `origin/main`. Commit your changes first.
Inputs are clean checkouts at the [pinned revisions or descendants](../containers/README.md#prepare-dependencies).

| Exit | Result | Before a merge |
| --- | --- | --- |
| `0` | Same Entries, nothing worse | Passes |
| `1` | Worse yield | Fix it or explain it |
| `2` | Entries added or removed, nothing worse | Passes |
| `3` | Comparison failed | Read the message |

| Option | Default |
| --- | --- |
| `--base main` | Where the head left `origin/main` |
| `--head my-branch` | `HEAD` |
| `--description benchmarks/elmm/dev.toml` | `benchmarks/elmm/master.toml` |
| `--variant sp` | `dp`. A [weekly run](../.github/workflows/elmm-sp.yml) compares `sp`. |
| `--jobs 4` | 2 |
| `--fortran gfortran-15` | `gfortran` |

## Reading the report

Yield is worse if a Routine has more of any of these:

- Nests on the host
- Sequential loops. Those of added Entries count only if the Routine also lost an Entry.
- host statements that take arrays from the device. Those that FTC writes to gather Lists don't count
  if the Routine gained an Entry. They appear as `Gather cost`.
- host statements that bring every value back or end the stay on the device

It is also worse if such a statement did so under a condition before and now always does.

**Generated files** — `Generated files: 3460 equal, 1 only in the base, 1 only in the head` counts the
`.f90`, `.cu` and `.hpp` files. A changed file is listed for both sides.
Hashes and folders in names and texts don't count. If a source calls another Entry than before,
that alone doesn't show. The files never affect the exit status.

A refactoring kept the generated code if both `only in` counts are 0.

## Kept preparations

Worktrees share `$XDG_CACHE_HOME/ftc/check-elmm` (default `~/.cache/ftc/check-elmm`) and prepare one at a time.
`Reusing` names a kept preparation. It is used again only if all of these are the same:

- the Git trees of `compiler/` without its tests, of the description's folder and of each input
- the variant and the paths of the inputs
- the path and version of the preprocessor
- the versions of Python, fparser and islpy

A preparation can read no other file of the repository. An input with local changes or a symbolic link is refused.

Each folder holds `export/`, `preparation/` and `preparation.log`, about 200 MB for ELMM.
Delete folders to free space.
