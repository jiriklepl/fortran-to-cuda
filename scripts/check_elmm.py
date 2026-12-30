"""
Compare what the compiler of two commits prepares of ELMM.

python scripts/check_elmm.py --input elmm=PATH --input PoisFFT=PATH \\
    --input VkFFT=PATH --input solver=PATH

Each commit prepares its own `benchmarks/elmm/master.toml` with its own
compiler. Only committed files count. Nothing is built.

Preparations are kept in $XDG_CACHE_HOME/ftc/check-elmm (~/.cache by default).
One is used again when everything that it reads is the same, so a kept base
leaves only the head to prepare.

It prints the generated files that differ, then the yield: **Entries**,
**Nests** on the host, **Sequential loops**, arrays that host code takes from
the device, and host code that brings every value back or ends the stay on it.

It exits with:
- 0 when the head has the same **Entries** and yields nothing worse;
- 1 when the head yields less;
- 2 when **Entries** were added or removed, but nothing yields worse;
- 3 when the comparison could not run.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

from git_tools import (
    SetupError,
    export_commit,
    find_root,
    resolve_commit,
    run_git,
)

DESCRIPTION = Path("benchmarks/elmm/master.toml")

# What a preparation reads of the compiler, relative to the repository.
COMPILER = "compiler"
COMPILER_TESTS = "compiler/tests"

# The packages that the compiler imports, as in the `compiler` group of
# pyproject.toml.
COMPILER_PACKAGES = ("fparser", "islpy")

# Variables that lead the preprocessor to files outside the inputs.
# A preparation runs without them.
SEARCH_PATHS = {
    "CPATH",
    "C_INCLUDE_PATH",
    "GCC_EXEC_PREFIX",
    "COMPILER_PATH",
}

# Git's mode of a symbolic link.
LINK = "120000 "

# The exit statuses.
SAME = 0
WORSE = 1
OTHER_ENTRIES = 2
CANNOT_COMPARE = 3

# The lines of a failed preparation's log that the message repeats.
LOG_TAIL = 20

# The suffixes of the generated files that are compared.
GENERATED_SUFFIXES = {".f90", ".cu", ".hpp"}

# The hashes and IDs that the compiler writes in names, paths and records.
# A change of the compiler can change them all, so `*` stands for each.
# Constants of a program can be long hexadecimal numbers too, so each pattern
# also matches what surrounds the hash.
HASHES = (
    # An **Entry**, or the module of its **Entry nests**
    re.compile(r"(fort_(?:shared|inline)_)[0-9a-f]{12}(?![0-9a-f])"),
    # A variable whose full name would be too long
    re.compile(r"(fort_)[0-9a-f]{16}\b"),
    # The folder of an **Entry**
    re.compile(r"(resident/entries/)[0-9a-f]{16}(?=/)"),
    # A copy of a source, such as resident/configured/0123456789ab_flow.f90
    re.compile(r"(resident/(?:\w+/)+)[0-9a-f]{12}(?=_)"),
    # A queued launch
    re.compile(
        r"(fort_scope_graph_enqueue(?:_members)?_v1\(\s*\w+\s*,\s*)"
        r"[0-9]+(?=ULL\b)"
    ),
    # The numerical build contract
    re.compile(r"(numerical build contract: \S+ )[0-9a-f]{64}\b"),
    # Records of the runtime trace
    re.compile(r'(")[0-9a-f]{64}(?=")'),
)


class Options(NamedTuple):
    """What both sides prepare, and with which tools."""

    # The repository that holds both commits.
    root: Path

    # Relative to the repository.
    description: Path

    variant: str

    # The checkout of each input of the description.
    inputs: Mapping[str, Path]

    fortran: str
    jobs: int


class Side(NamedTuple):
    """The base or the head, with the folder that keeps its preparation."""

    label: str
    commit: str
    folder: Path

    @property
    def export(self) -> Path:
        """The files of the commit that the preparation reads."""
        return self.folder / "export"

    @property
    def preparation(self) -> Path:
        return self.folder / "preparation"

    @property
    def log(self) -> Path:
        """What the preparation printed."""
        return self.folder / "preparation.log"

    @property
    def marker(self) -> Path:
        """A file that exists once the preparation is complete."""
        return self.folder / "complete"

    def describe(self) -> str:
        """Write the side as `base 53413054`."""
        return f"{self.label} {self.commit[:8]}"


def find_cache() -> Path:
    """Find the folder of kept preparations, which all worktrees share."""
    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return home.resolve() / "ftc/check-elmm"


def identify_input(name: str, path: Path) -> str:
    """
    Return the Git tree of an input.

    Refuse what the tree would not show: local changes, ignored files among
    them, and what a symbolic link leads to. The compiler can read all of it.
    """
    try:
        changes = run_git(
            path,
            "status",
            "--porcelain",
            "--ignored",
            # The user's settings may hide these.
            "--untracked-files=all",
            "--ignore-submodules=none",
        )
        files = run_git(path, "ls-tree", "-r", "HEAD").splitlines()
        tree = run_git(path, "rev-parse", "HEAD^{tree}").strip()
    except SetupError as error:
        raise SetupError(f"input {name} is no Git checkout: {error}") from None

    if changes:
        first = changes.splitlines()[0]
        raise SetupError(
            f"input {name} has files that are not committed, such as `{first}`;"
            f" give a clean checkout, for example a new worktree of {path}"
        )

    for file in files:
        if file.startswith(LINK):
            link = file.partition("\t")[2]
            raise SetupError(
                f"input {name} holds a symbolic link, {link}: a change of the"
                " file that it leads to would go unnoticed"
            )
    return tree


def identify_preparation(commit: str, options: Options) -> str:
    """
    Hash everything that the preparation of a commit reads.

    It reads no other file of the commit, since `prepare` exports only these.
    """
    root = options.root
    folder = options.description.parent
    fortran = shutil.which(options.fortran)
    if fortran is None:
        raise SetupError(f"there is no {options.fortran}")

    compiler = run_git(root, "ls-tree", commit, f"{COMPILER}/").splitlines()
    key = [
        [line for line in compiler if not line.endswith(f"\t{COMPILER_TESTS}")],
        run_git(root, "rev-parse", f"{commit}:{folder}"),
        str(options.description),
        options.variant,
        [
            (name, str(path), identify_input(name, path))
            for name, path in sorted(options.inputs.items())
        ],
        fortran,
        subprocess.run(
            [fortran, "--version"], capture_output=True, text=True, check=False
        ).stdout,
        platform.python_version(),
        [version(package) for package in COMPILER_PACKAGES],
    ]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


@contextmanager
def lock_cache() -> Generator[int]:
    """Let one comparison prepare at a time, on this machine."""
    path = find_cache() / "prepare.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Waiting for {path}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield lock.fileno()


def prepare(side: Side, options: Options) -> None:
    """Prepare a side, unless its preparation is kept."""
    if not side.marker.is_file():
        with lock_cache() as lock:
            # Another comparison may have prepared it meanwhile.
            if not side.marker.is_file():
                prepare_anew(side, options, lock)
                return

    print(f"Reusing {side.describe()} in {side.folder}", flush=True)


def prepare_anew(side: Side, options: Options, lock: int) -> None:
    """Prepare a side in its folder, and mark the folder as complete."""
    # An interrupted preparation left the folder.
    # Its compiler has ended, as it would hold the lock otherwise.
    if side.folder.exists():
        shutil.rmtree(side.folder)

    export_commit(
        options.root,
        side.commit,
        side.export,
        COMPILER,
        str(options.description.parent),
        f":(exclude){COMPILER_TESTS}",
    )
    command = [
        *(sys.executable, "-m", "compiler.resident"),
        str(side.export / options.description),
        *("--output", str(side.preparation), "--prepare-only"),
        *("--variant", options.variant, "--fortran", options.fortran),
        *("--jobs", str(options.jobs)),
    ]
    for name, path in options.inputs.items():
        command += ["--input", f"{name}={path}"]

    print(f"Preparing {side.describe()}; it logs to {side.log}", flush=True)
    with side.log.open("w") as log:
        status = subprocess.run(
            command,
            # Python looks for the compiler here first.
            cwd=side.export,
            env={
                name: value
                for name, value in os.environ.items()
                if name not in SEARCH_PATHS
            },
            pass_fds=(lock,),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode

    if status != 0:
        tail = side.log.read_text(errors="replace").splitlines()[-LOG_TAIL:]
        raise SetupError(
            f"the preparation of {side.describe()} failed with exit status "
            f"{status}; it logged to {side.log}:\n"
            + "\n".join(f"  {line}" for line in tail)
        )

    if identify_preparation(side.commit, options) != side.folder.name:
        raise SetupError(
            f"an input or a tool changed while preparing {side.describe()}"
        )

    side.marker.touch()


def mask_hashes(text: str) -> str:
    """Write `*` for each hash and ID in a path or a text."""
    for pattern in HASHES:
        text = pattern.sub(r"\1*", text)
    return text


class GeneratedFile(NamedTuple):
    """What a generated file is compared by."""

    # Relative to the preparation, without hashes.
    masked_path: str

    # The digest of the text without hashes and the path of its side.
    digest: str


def read_generated_files(side: Side) -> dict[str, GeneratedFile]:
    """
    Read the generated files of a side.

    The keys are paths as the report writes them, which name the **Routine**
    and lines of an **Entry**.
    """
    from compiler.resident.yields import read_entry_key

    packages = json.loads((side.preparation / "packages.json").read_text())
    entries = {
        Path(entry["directory"]): read_entry_key(entry).format()
        for package in packages
        for entry in package["entries"]
    }

    files = {}
    for file in sorted(side.preparation.rglob("*")):
        if file.suffix not in GENERATED_SUFFIXES or not file.is_file():
            continue

        path = str(file.relative_to(side.preparation))
        label = f" ({entries[file.parent]})" if file.parent in entries else ""

        # The sources of an application may not be UTF-8.
        text = os.fsdecode(file.read_bytes()).replace(f"{side.folder}/", "")
        files[path + label] = GeneratedFile(
            mask_hashes(path),
            hashlib.sha256(os.fsencode(mask_hashes(text))).hexdigest(),
        )
    return files


def compare_files(base: Side, head: Side) -> None:
    """Print the generated files that only one side has with that text."""
    before = read_generated_files(base)
    now = read_generated_files(head)
    equal = Counter(before.values()) & Counter(now.values())
    print(
        f"Generated files: {equal.total()} equal, "
        f"{len(before) - equal.total()} only in the base, "
        f"{len(now) - equal.total()} only in the head"
    )

    differing = []
    for side, files in ((base, before), (head, now)):
        left = equal.copy()
        for path, file in files.items():
            if left[file]:
                left[file] -= 1
            else:
                differing.append((mask_hashes(path), side.label, path))

    # The two sides of a changed file come one after the other.
    for _, label, path in sorted(differing):
        print(f"  {label}: {path}")


def compare_yields(base: Side, head: Side) -> int:
    """Print how the yield of the sides differs; return the exit status."""
    from compiler.resident.comparison import print_comparison, read_preparation

    preparations = []
    for side in (base, head):
        try:
            preparations.append(read_preparation(side.preparation))
        except ValueError as error:
            raise SetupError(
                f"cannot read the preparation of {side.describe()}: {error}"
            ) from None

    before, now = preparations
    comparison = print_comparison(base.label, before, head.label, now)
    if comparison.worse:
        print("The head yields less than the base.")
        return WORSE

    if comparison.entries_changed:
        print("The head yields no less than the base, with other entries.")
        return OTHER_ENTRIES

    print("The head yields what the base does, with the same entries.")
    return SAME


def read_inputs(items: Sequence[str]) -> dict[str, Path]:
    """Read the `NAME=PATH` of each `--input`."""
    inputs = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SetupError(f"an input is NAME=PATH: {item}")
        inputs[name] = Path(path).resolve()
    return inputs


def check(arguments: argparse.Namespace) -> int:
    """Compare the base with the head; return the exit status."""
    options = Options(
        find_root(),
        arguments.description,
        arguments.variant,
        read_inputs(arguments.input),
        arguments.fortran,
        arguments.jobs,
    )

    def find_side(label: str, commit: str) -> Side:
        key = identify_preparation(commit, options)
        return Side(label, commit, find_cache() / key)

    head_commit = resolve_commit(options.root, arguments.head)
    base_commit = (
        resolve_commit(options.root, arguments.base)
        if arguments.base
        else run_git(
            options.root, "merge-base", "origin/main", head_commit
        ).strip()
    )
    head = find_side("head", head_commit)
    base = find_side("base", base_commit)

    # The head comes first, as it is what may fail.
    for side in (head, base):
        prepare(side, options)

    # The compiler of the head compares the two.
    sys.path.insert(0, str(head.export))
    try:
        compare_files(base, head)
        return compare_yields(base, head)
    except (ImportError, KeyError, TypeError, ValueError) as error:
        # A commit from before the current records, or a damaged one.
        raise SetupError(
            f"cannot compare {base.folder} with {head.folder}:"
            f" {type(error).__name__}: {error}"
        ) from error


def main() -> int:
    """Run the comparison that the command line asks for."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", action="append", default=[], metavar="NAME=PATH"
    )
    parser.add_argument(
        "--base", help="a commit; where the head left origin/main by default"
    )
    parser.add_argument("--head", default="HEAD", help="HEAD by default")
    parser.add_argument(
        "--description",
        type=Path,
        default=DESCRIPTION,
        help=f"relative to the repository; {DESCRIPTION} by default",
    )
    parser.add_argument("--variant", default="dp", help="dp by default")
    parser.add_argument(
        "--fortran",
        default="gfortran",
        help="preprocesses the sources; gfortran by default",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="entries compiled at a time; 2 by default",
    )
    try:
        arguments = parser.parse_args()
    except SystemExit as stop:
        # A wrong command line, or --help.
        return CANNOT_COMPARE if stop.code else SAME

    try:
        return check(arguments)
    except (SetupError, OSError) as error:
        print(f"check_elmm: {error}", file=sys.stderr)
        return CANNOT_COMPARE


if __name__ == "__main__":
    sys.exit(main())
