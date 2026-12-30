"""
Compare what two revisions of the compiler prepare of an application.

Run it from the repository, with a base revision such as `main` and the
paths of the inputs that the description names:

python scripts/check_elmm.py --base main \\
    --input elmm=PATH --input PoisFFT=PATH \\
    --input VkFFT=PATH --input solver=PATH

It compares the base with the commit that --head names (HEAD by default).
Both revisions are resolved before waiting for any preparation.
Each revision runs from a Git export. Local compiler edits have no effect.

The description is `benchmarks/elmm/master.toml` and the variant `dp` unless
`--description` and `--variant` name others.
The description's path is relative to the repository, and each revision
prepares its own file at that path.
The head's compiler checks the inputs before either preparation and compares
the results. The base checks the inputs it needs against its own description.
The gate prepares the base first, then the head. It builds nothing.
It reuses completed preparations in $XDG_CACHE_HOME/ftc/check-elmm
(default ~/.cache/ftc/check-elmm), also those of other commits, when
everything that a preparation can read is the same: the committed files other
than tests, docs and scripts, the description, the variant, the files of the
inputs, the preprocessor, and the versions of Python, fparser and islpy. The
path of an input counts if the compiler reads it in place. Only the same commit
is reused if a path beside the description contains `..`. It prepares afresh
when it cannot identify all of these; docs/verification.md lists the cases.
Comparisons sharing a cache folder prepare one side at a time. Reuse does not
wait for the preparation lock.

It prints the two commits and the report's folder. Then it says how many
generated .f90, .cu and .hpp files it compared, how many changed and how many
only one side has, and lists those. In their texts it ignores the path of the
folder that holds the export and the preparation, and the hashes and graph IDs
that the compiler writes. These files do not affect the exit status.

Then it prints the totals of **Entries** and of the **Nests** they cover on
each revision, and:
- what the head yields better and worse than the base, as `--compare` of
  `python -m compiler.resident` says it;
- how many host statements end the stay on the device or bring every value
  back on each side, and how many of them do so unconditionally; then, by
  routine, those that changed, each with its file, lines and condition;
- added, removed and moved **Entries** by **Routine key** and the lines of
  their **Nests**, with both sets of lines for moves;
- the **Nests** on the host of each routine where they differ, on both sides,
  with their reasons. A head **Nest** that lies inside one base **Nest**, and
  overlaps no other, says so.

A host statement of the head pairs with one of the base in its routine by its
text, and by order where the text repeats; one without a partner shows as added
or removed. A routine with more host statements that end the stay or bring
every value back, or with more **Nests** on the host, yields worse, whatever
their conditions or wherever the **Nests** lie. So does a paired statement that
ended the stay only under a condition and now does always. A condition that
changes otherwise grades nothing.
A base prepared before its yield said where its host code is takes that from
the records of its preparation.

Each side of the report has an export, preparation and log. Links point
into the cache. Treat those files as shared across reports.

With --expectations FILE it also lists added and removed refusals and checks
the head's source Nests against the TOML file. It prints the yield comparison
even when an expectation fails.

It exits with:
- 0 when the head has the same **Entries** and yields nothing worse, even if
  their generated code changed;
- 1 when the head yields less, even if its **Entries** changed;
- 2 when **Entries** were added or removed, but nothing yields worse;
- 3 when the comparison could not run: a revision that cannot be resolved or
  exported, an input that is missing or not what the description pins, or a
  preparation that failed or is incomplete, or invalid expectations;
- 4 when the comparison ran and a head expectation failed, even on worse yield.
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
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from elmm_expectations import check_expectations, read_expectations
from git_tools import (
    SetupError,
    export_commit,
    find_root,
    resolve_commit,
    run_git,
)

# Import the head's compiler only after use_compiler_of selects its export.
if TYPE_CHECKING:
    from collections.abc import Generator

    from compiler.resident.comparison import Preparation
    from compiler.resident.yields import EntryKey

DESCRIPTION = Path("benchmarks/elmm/master.toml")
VARIANT = "dp"

# Folders of the repository that no preparation reads, unless its description
# lies there.
# Any other file counts, so an unknown one cannot be missed.
SKIPPED_FOLDERS = (
    ".github",
    "compiler/tests",
    "containers",
    "docs",
    "scripts",
)

# `..` as a folder of a path, but not `...` or `1..n`.
PARENT_FOLDER = re.compile(rb"(?<![\w.])\.\.(?![\w.])")

# The packages that the compiler imports, as in the `compiler` group of
# pyproject.toml.
COMPILER_PACKAGES = ("fparser", "islpy")

# The exit statuses.
SAME = 0
WORSE = 1
OTHER_ENTRIES = 2
CANNOT_COMPARE = 3
UNMET = 4

# The lines of a failed preparation's log that the message repeats.
LOG_TAIL = 20

# The suffixes of the generated files that are compared.
GENERATED_SUFFIXES = {".f90", ".cu", ".hpp"}

# Paths of generated files that hold a hash:
# - resident/entries/0123456789abcdef/shared_entry.cu, for an **Entry**
# - resident/extracted/fort_inline_0123456789ab.f90, for its **Entry nests**,
#   with the same first digits
# - resident/configured/0123456789ab_flow.f90, for a copy of a source
ENTRY_PATH = re.compile(r"^(resident/entries/)([0-9a-f]{16})(?=/)")
NESTS_PATH = re.compile(
    r"^(resident/extracted/fort_inline_)([0-9a-f]{12})(?=\.f90$)"
)
COPY_PATH = re.compile(
    r"^(resident/(?!entries/)(?:.+/)?)([0-9a-f]{12})(?=_[^/]+$)"
)

# The paths of the modules that an **Entry** has, with their hash masked: that
# of its **Entry nests** and its interface.
NESTS_MODULE = "resident/extracted/fort_inline_*.f90"
INTERFACE = "resident/entries/*/shared_interface.f90"

# The record of every **Entry** that the compiler kept, with its folder.
ENTRIES_RECORD = "resident/entries/device-entries.json"

# The kind of the files of **Entries** and of their **Entry nests**.
# It sorts before all other kinds, which are paths or file names.
ENTRY_KIND = ""

# What stands for the folder of the export and the preparation in a text.
ROOT = "<root>/"

# Names in generated text that hold a hash, and what each refers to:
# - fort_shared_0123456789ab and cpp_fort_shared_0123456789ab, an **Entry**
# - fort_inline_0123456789ab, the module of its **Entry nests**
# - fort_0123456789abcdef, a variable whose full name would be too long
# - the paths above, a file
#
# Patterns for texts start with fixed characters, which `re` finds several
# times faster than a choice or a word boundary.
HASHED_NAMES = (
    re.compile(r"(fort_(?:shared|inline)_)([0-9a-f]{12})(?![0-9a-f])"),
    re.compile(r"(fort_)([0-9a-f]{16})\b"),
    re.compile(rf"({ROOT}preparation/resident/entries/)([0-9a-f]{{16}})(?=/)"),
    re.compile(rf"({ROOT}preparation/resident/(?:\w+/)+)([0-9a-f]{{12}})(?=_)"),
)

# IDs in generated text that do not affect what the code computes.
# They are dropped, so exchanged IDs do not count as a change:
# - the graph ID, a hash in decimal digits, of a queued launch
# - the digest of the numerical build contract, whose options the next line
#   lists
# - the hashes of trace records, in the statements that set them
GRAPH_ID = re.compile(
    r"(fort_scope_graph_enqueue(?:_members)?_v1\(\s*\w+\s*,\s*)"
    r"[0-9]+(?=ULL\b)"
)
CONTRACT_DIGEST = re.compile(
    r"(// Compiler numerical build contract: \S+ )[0-9a-f]{64}\b"
)
TRACE_STATEMENT = re.compile(
    r"fort_(?:entry|worker)_trace(?:\.implementation)?\([^;]*\);"
)
TRACE_ID = re.compile(r'"[0-9a-f]{64}"')


class Side(NamedTuple):
    """One of the two revisions, with its folder in the report."""

    # Such as `base main` or `HEAD`.
    label: str

    commit: str
    folder: Path

    @property
    def export(self) -> Path:
        """The folder of the files of the side's commit."""
        return self.folder / "export"

    @property
    def preparation(self) -> Path:
        """The folder of the revision's preparation."""
        return self.folder / "preparation"

    @property
    def log(self) -> Path:
        """What the preparation printed."""
        return self.folder / "preparation.log"

    def describe(self) -> str:
        """Write the side as `base main (53413054...)`."""
        return f"{self.label} ({self.commit})"


def make_report_folder(report: Path | None) -> Path:
    """Make the report's folder: `report`, or a new temporary one."""
    if report is None:
        return Path(tempfile.mkdtemp(prefix="check-elmm."))

    try:
        report.mkdir(parents=True)
    except FileExistsError:
        raise SetupError(f"the report's folder exists: {report}") from None
    except OSError as error:
        raise SetupError(
            f"could not make the report's folder: {error}"
        ) from None
    return report.resolve()


def read_inputs(items: Sequence[str]) -> dict[str, Path]:
    """Read the `NAME=PATH` of each `--input`."""
    given: dict[str, Path] = {}
    for item in items:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            raise SetupError(f"an input is NAME=PATH: {item}")

        given[name] = Path(path)
    return given


def use_compiler_of(root: Path, side: Side) -> None:
    """
    Make the compiler of the side's export the one that this process imports.

    Only committed files count, as in the pre-push hook.
    """
    sys.path.insert(0, str(side.export))

    # For older heads, supply only the missing comparison module.
    # The requested head still provides its own yield calculations.
    reporting = Path("compiler/resident/comparison.py")
    if not (side.export / reporting).is_file():
        import compiler.resident

        folder = side.folder / "reporting"
        export_commit(root, "HEAD", folder, path=str(reporting))
        compiler.resident.__path__.append(str(folder / reporting.parent))


def check_description(
    side: Side, description: Path, variant: str, given: Mapping[str, Path]
) -> dict[str, Path]:
    """
    Check the variant and the inputs against the side's description.

    Returns the resolved path of each input.
    """
    from compiler.resident.application import check_inputs, load

    try:
        application = load(side.export / description)
    except (OSError, ValueError) as error:
        raise SetupError(
            f"{side.describe()} has no description {description} "
            f"that reads: {error}"
        ) from None

    if variant not in application.variants:
        raise SetupError(
            f"{description} has no variant {variant}; it has "
            + ", ".join(application.variants)
        )

    try:
        return check_inputs(application, given, application.inputs)
    except ValueError as error:
        raise SetupError(str(error)) from None


class PreparationOptions(NamedTuple):
    """Settings shared by both revisions of the compiler."""

    # The repository that holds both commits.
    root: Path

    description: Path
    variant: str
    inputs: Mapping[str, Path]
    fortran: str
    jobs: int


def prepare(
    side: Side, options: PreparationOptions, lock_fd: int | None
) -> None:
    """Prepare the description with the side's compiler, into its folder."""
    command = [
        sys.executable,
        "-m",
        "compiler.resident",
        str(side.export.resolve() / options.description),
        "--output",
        str(side.preparation.resolve()),
        "--variant",
        options.variant,
        "--jobs",
        str(options.jobs),
        "--prepare-only",
        "--fortran",
        options.fortran,
    ]
    for name, path in options.inputs.items():
        command += ["--input", f"{name}={path}"]

    print(f"Preparing {side.describe()}; it logs to {side.log}", flush=True)
    with side.log.open("w") as log:
        # The export's folder comes first on the module path, so the side's
        # own compiler runs.
        status = subprocess.run(
            command,
            cwd=side.export,
            # Keep the lock if the compiler outlives this comparison.
            pass_fds=() if lock_fd is None else (lock_fd,),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode

    if status != 0:
        tail = side.log.read_text(errors="replace").splitlines()[-LOG_TAIL:]
        raise SetupError(
            f"the preparation of {side.describe()} failed with exit status "
            f"{status}; its report is in {side.folder}:\n"
            + "\n".join(f"  {line}" for line in tail)
        )


def read_preparation(side: Side) -> Preparation:
    """Name the revision and report if a preparation is incomplete."""
    from compiler.resident.comparison import read_preparation as read_folder

    try:
        return read_folder(side.preparation)
    except ValueError as error:
        raise SetupError(
            f"the preparation of {side.describe()} is incomplete: {error}; "
            f"its report is in {side.folder}"
        ) from None


def hash_file(path: Path) -> str:
    """Hash a regular file without reading it all into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hash_tree(root: Path) -> str:
    """Include local, untracked and ignored files. Skip Git's own metadata."""
    files = []
    for path in sorted(root.iterdir()):
        if path.name == ".git":
            continue

        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            digest = hash_tree(path)
        elif stat.S_ISREG(mode):
            digest = hash_file(path)
        else:
            raise OSError(f"Cannot identify {path}")

        files.append((path.name, stat.S_ISDIR(mode), digest))

    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def get_cache_root() -> Path:
    """Worktrees share this folder even when a side cannot be cached."""
    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return home.resolve() / "ftc/check-elmm"


@contextmanager
def lock_preparation() -> Generator[int | None]:
    """Share the lock with the compiler until the result is published."""
    path = get_cache_root() / "prepare.lock"
    with ExitStack() as stack:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Waiting for {path}", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as error:
            print(
                f"Cannot lock {path}: {error}. Continuing without a lock.",
                file=sys.stderr,
            )
            yield None
        else:
            yield lock.fileno()


def identify_committed_files(
    side: Side, options: PreparationOptions
) -> list[str]:
    """
    List the committed files that a preparation can read.

    Each comes with its mode and hash, as `git ls-tree` writes it. The folder
    of the description counts in full, since sources can include other files.
    The commit stands for all files if a path may lead out of that folder.
    """
    folder = options.description.parent
    if any(
        PARENT_FOLDER.search(path.read_bytes())
        for path in (side.export / folder).rglob("*")
        if path.is_file()
    ):
        return [side.commit]

    def can_be_read(file: str) -> bool:
        _, _, name = file.partition("\t")
        path = PurePosixPath(name)
        return path.is_relative_to(folder) or not (
            path.suffix == ".md"
            or any(map(path.is_relative_to, SKIPPED_FOLDERS))
        )

    files = run_git(
        options.root,
        "ls-tree",
        "-r",
        "-z",
        side.commit,
        errors="surrogateescape",
    )
    return list(filter(can_be_read, files.split("\0")))


def identify_input(path: Path) -> tuple[str, str]:
    """
    Hash the checkout that an input lies in, and name its folder there.

    Sources read in place can include files beside that folder.
    """
    top = Path(
        run_git(
            path, "rev-parse", "--show-toplevel", errors="surrogateescape"
        ).removesuffix("\n")
    )

    # Git variables such as GIT_WORK_TREE can name another checkout.
    if not path.is_relative_to(top):
        raise OSError(f"Cannot identify {path}")
    return hash_tree(top), str(path.relative_to(top))


def find_cache_folder(side: Side, options: PreparationOptions) -> Path | None:
    """Locate matching preparations if all they read can be identified."""
    # Those search paths can supply headers or tools outside the inputs.
    if any(
        os.getenv(name)
        for name in (
            "CPATH",
            "C_INCLUDE_PATH",
            "GCC_EXEC_PREFIX",
            "COMPILER_PATH",
        )
    ):
        return None

    try:
        executable = shutil.which(options.fortran)
        if not executable or not Path(executable).is_absolute():
            return None

        preprocessor = (
            options.fortran,
            executable,
            hash_file(Path(executable)),
        )
        packages = [version(name) for name in COMPILER_PACKAGES]
        committed = identify_committed_files(side, options)

        # `accepts_inputs` checks the commits and paths of the inputs.
        inputs = [
            (name, identify_input(path))
            for name, path in sorted(options.inputs.items())
        ]
    except (OSError, PackageNotFoundError, SetupError):
        return None

    key = json.dumps(
        [
            committed,
            str(options.description),
            options.variant,
            preprocessor,
            platform.python_version(),
            packages,
            inputs,
        ]
    )
    return get_cache_root() / hashlib.sha256(key.encode()).hexdigest()


def make_completion_record(side: Side) -> str:
    """
    Name the prepared commit and detect moved or damaged output.

    The hashes also cover files outside the comparison records.
    """
    output = side.preparation.resolve()
    return json.dumps(
        {
            "commit": side.commit,
            "output": str(output),
            "preparation": hash_tree(output),
            "log": hash_file(side.log),
            "export": hash_tree(side.export),
        }
    )


def link_preparation(side: Side, folder: Path) -> None:
    """Keep the original output path, including in expansions of __FILE__."""
    for path in (side.preparation, side.log):
        path.symlink_to(folder / path.name)


def accepts_inputs(
    side: Side, options: PreparationOptions, cached: Side
) -> bool:
    """
    Recheck the inputs used by this preparation with its own compiler.

    An input that the preparation read in place must have the same path.
    """
    if not options.inputs:
        return True

    # A base may require a clean Git index even when the head permits edits.
    # Run in the fresh export.
    # If validation fails, prepare normally to log the compiler's diagnostic.
    validate = """
import json
import sys
from pathlib import Path
from compiler.resident.application import check_inputs, load

application = load(Path(sys.argv[1]))
paths = {name: Path(path) for name, path in json.load(sys.stdin).items()}
prepared = Path(sys.argv[2])
used = {
    name: Path(path)
    for name, path in json.loads(prepared.read_text())["inputs"].items()
}
check_inputs(application, paths, used)

# The preparation holds the copies of all other inputs.
if any(
    path != paths[name] and not path.is_relative_to(prepared.parent)
    for name, path in used.items()
):
    sys.exit("An input used in place has moved")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            validate,
            str(options.description),
            str(cached.preparation.resolve() / "prepared.json"),
        ],
        input=json.dumps(options.inputs, default=str),
        cwd=side.export,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def reuse_preparation(
    side: Side, options: PreparationOptions, cache: Path | None
) -> Preparation | None:
    """Link the report to a complete preparation with valid inputs."""
    if cache is None:
        return None

    for marker in cache.glob("*/complete"):
        try:
            record = marker.read_text()
            cached = side._replace(
                commit=json.loads(record)["commit"], folder=marker.parent
            )
            if record != make_completion_record(cached):
                continue
            result = read_preparation(cached)
        except (KeyError, OSError, SetupError, TypeError, ValueError):
            continue

        if not accepts_inputs(side, options, cached):
            continue

        link_preparation(side, cached.folder)
        print(
            f"Reusing {side.describe()}, prepared from commit {cached.commit} "
            f"in {cached.preparation}",
            flush=True,
        )
        return result
    return None


def prepare_side(side: Side, options: PreparationOptions) -> Preparation:
    """Reuse a completed preparation without waiting for another side."""
    result = reuse_preparation(side, options, find_cache_folder(side, options))
    if result is not None:
        return result

    with lock_preparation() as lock_fd:
        # Both the inputs and the available preparations may have changed.
        cache = find_cache_folder(side, options)
        result = reuse_preparation(side, options, cache)
        if result is not None:
            return result
        return prepare_new(side, options, cache, lock_fd)


def prepare_new(
    side: Side,
    options: PreparationOptions,
    cache: Path | None,
    lock_fd: int | None,
) -> Preparation:
    """Prepare in a new, permanent folder and publish the completed result."""
    if cache is not None:
        try:
            cache.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=cache))
        except OSError as error:
            print(f"Cache unavailable: {error}", file=sys.stderr)
            cache = None
        else:
            # Source paths in prepared.json can point into the export.
            shutil.move(side.export, folder / "export")
            side.export.symlink_to(folder / "export")
            link_preparation(side, folder)

    prepare(side, options, lock_fd)
    result = read_preparation(side)

    # Do not publish under an old key if an input changed while preparing.
    if cache is not None and cache == find_cache_folder(side, options):
        # A partial marker cannot match the complete record.
        marker = side.preparation.resolve().parent / "complete"
        try:
            marker.write_text(make_completion_record(side))
        except OSError as error:
            print(
                f"Could not cache {side.describe()}: {error}", file=sys.stderr
            )

    return result


def compare_preparations(
    base: str, before: Preparation, head: str, found: Preparation
) -> int:
    """
    Print how the preparation `found` of `head` differs from `before`, that of
    `base`; return the exit status.
    """
    from compiler.resident.comparison import print_comparison

    comparison = print_comparison(base, before, head, found)
    if comparison.worse:
        print(f"{head} yields less than {base}.")
        return WORSE

    # Older heads compare by span and return only the yield differences.
    changed = getattr(comparison, "entries_changed", None)
    if changed is None:
        changed = before.entries != found.entries

    if changed:
        print(f"{head} yields no less than {base}, with other entries.")
        return OTHER_ENTRIES

    print(f"{head} yields what {base} does, with the same entries.")
    return SAME


class GeneratedFile(NamedTuple):
    """A generated file, with the hashes in its text apart from the text."""

    # Relative to the preparation.
    path: str

    # The digest of the text without its root, hashes and IDs.
    digest: str

    # The hashes of the names in the text, by pattern and then in order.
    # For a module of an **Entry**, the first is that of its own name.
    # The hash of a copy is not one of them: the text has its source instead.
    hashes: tuple[str, ...]


class GroupKey(NamedTuple):
    """What tells a group of generated files from the others of a side."""

    # `ENTRY_KIND`, `*_flow.f90` for the copies of a source of that name, or
    # the path of a file on its own.
    kind: str

    # The hash in the paths, or nothing for a file on its own.
    # Copies have the path of their source, from which their hash is made.
    identity: str


class RecordedEntry(NamedTuple):
    """An **Entry**, with the source that its lines refer to."""

    key: EntryKey

    # The text of that source without the path of its side's folder.
    # Empty if there is no such file.
    source: bytes

    # The text of each of the **Entry nests** there.
    nests: tuple[bytes, ...]


class FileGroup(NamedTuple):
    """
    Generated files that belong together, or one file on its own.

    An **Entry**'s files and the module of its **Entry nests** form a group,
    and so do the copies of one source, with or without a hash in their names.
    """

    identity: str

    # None if `ENTRIES_RECORD` names none for these files.
    entry: RecordedEntry | None

    # By path, with the hash masked.
    # The path of a copy whose name has no hash is written as if it had one.
    files: dict[str, GeneratedFile]

    def describe(self, file: GeneratedFile) -> str:
        """Write the path of a file, with its **Entry**."""
        if self.entry is None:
            return file.path
        return f"{file.path} ({self.entry.key.format()})"

    def get_module_path(self) -> str | None:
        """Get the path of the module of **Entry nests**, if there is one."""
        nests = self.files.get(NESTS_MODULE)
        return nests.path if nests else None

    def get_entry_key(self) -> EntryKey | None:
        """Get the **Routine** and lines of the **Entry**, if there is one."""
        return self.entry.key if self.entry else None

    def get_nests(self) -> tuple[str, tuple[bytes, ...]] | None:
        """Get the **Routine** and source text of an **Entry**'s **Nests**."""
        if self.entry is None:
            return None
        return self.entry.key.routine, self.entry.nests

    def get_code(self) -> tuple[str | None, tuple[tuple[str, str], ...]]:
        """Get the **Routine** and the digest of each file, by its path."""
        return (
            self.entry.key.routine if self.entry else None,
            tuple((masked, file.digest) for masked, file in self.files.items()),
        )

    def get_defined_hashes(self) -> dict[str, str]:
        """Get the hash in the name of each module that the files define."""
        return {
            masked: self.files[masked].hashes[0]
            for masked in (NESTS_MODULE, INTERFACE)
            if masked in self.files and self.files[masked].hashes
        }


class GroupPair(NamedTuple):
    """The same group of files in both preparations."""

    before: FileGroup
    now: FileGroup


class Pairing(NamedTuple):
    """Which groups of the base and of the head are the same."""

    pairs: list[GroupPair]

    # The groups without a partner, in the same order as before.
    removed: Sequence[FileGroup]
    added: Sequence[FileGroup]


# Reads what a group can share with one of the other side.
# None is no evidence.
ReadEvidence = Callable[[FileGroup], object]


def pair_more(
    pairing: Pairing, read_evidence: ReadEvidence, *, equal_counts: bool
) -> Pairing:
    """
    Pair groups without a partner by one kind of evidence, in the order given.

    With `equal_counts`, evidence only pairs groups where equally many of each
    side share it.
    """
    removed: dict[object, list[FileGroup]] = {}
    for group in pairing.removed:
        removed.setdefault(read_evidence(group), []).append(group)

    added: dict[object, list[FileGroup]] = {}
    for group in pairing.added:
        added.setdefault(read_evidence(group), []).append(group)

    pairs = list(pairing.pairs)
    for evidence, before in removed.items():
        now = added.get(evidence, [])
        if evidence is not None and (
            len(before) == len(now) or not equal_counts
        ):
            pairs += map(GroupPair, before, now)

    paired_before = {pair.before.identity for pair in pairs}
    paired_now = {pair.now.identity for pair in pairs}
    return Pairing(
        pairs,
        [old for old in pairing.removed if old.identity not in paired_before],
        [new for new in pairing.added if new.identity not in paired_now],
    )


def pair_groups(
    kind: str, before: Sequence[FileGroup], now: Sequence[FileGroup]
) -> Pairing:
    """
    Pair the groups of one kind.

    Equal hashes pair first, or equal source paths for copies.
    A hash covers the whole files of a **Routine** and its **Helpers**, so it
    can change while an **Entry** stays the same.
    """
    pairing = Pairing([], before, now)
    for read_hash in (lambda group: group.identity, FileGroup.get_module_path):
        pairing = pair_more(pairing, read_hash, equal_counts=True)

    # Copies of different sources are different files, even with equal texts.
    if kind != ENTRY_KIND:
        return pairing

    def read_sources(groups: Sequence[FileGroup]) -> set[bytes]:
        """Read the sources that the lines of **Entries** refer to."""
        return {group.entry.source for group in groups if group.entry}

    same = read_sources(before) & read_sources(now)

    def has_same_source(group: FileGroup) -> bool:
        """Say whether a group's lines mean the same on both sides."""
        return group.entry is not None and group.entry.source in same

    def limit_to_other_sources(read_evidence: ReadEvidence) -> ReadEvidence:
        """Leave out the **Entries** that their lines identify."""
        return lambda group: (
            None if has_same_source(group) else read_evidence(group)
        )

    pairing = pair_more(
        pairing,
        lambda group: group.get_entry_key() if has_same_source(group) else None,
        equal_counts=True,
    )

    # The order tells repeated **Nests** apart, even where all of them moved.
    # Evidence that equally many groups share comes first.
    # Different **Nests** can have the same code, so code alone is weaker.
    for equal_counts in (True, False):
        for read_evidence in (
            lambda group: (group.get_nests(), group.get_code()),
            FileGroup.get_nests,
            FileGroup.get_code,
        ):
            pairing = pair_more(
                pairing,
                limit_to_other_sources(read_evidence),
                equal_counts=equal_counts,
            )

    # Lines come last here, since another **Entry** can move to them.
    return pair_more(
        pairing,
        limit_to_other_sources(FileGroup.get_entry_key),
        equal_counts=False,
    )


def read_entries(preparation: Path, side_root: str) -> dict[str, RecordedEntry]:
    """Read the **Entry** in each folder that `ENTRIES_RECORD` names."""
    from compiler.resident.yields import EntryKey

    # `packages.json` leaves out **Entries** that no package has.
    record = json.loads((preparation / ENTRIES_RECORD).read_text())

    sources: dict[str, bytes] = {}
    entries = {}
    for item in record["entries"]:
        # An earlier head also accepts `region` and `procedure`, the old names
        # of `entry_nests` and `routine`.
        nests = item.get("entry_nests") or item["region"]
        key = EntryKey(
            nests.get("routine") or nests["procedure"],
            tuple((first, last) for first, last in nests["source_loop_spans"]),
        )

        path = nests["source"]
        if path not in sources:
            # `__FILE__` can put the path of the folder into the text.
            text = Path(path).read_bytes() if Path(path).is_file() else b""
            sources[path] = text.replace(os.fsencode(side_root), b"")

        lines = sources[path].split(b"\n")
        entries[Path(item["directory"]).name] = RecordedEntry(
            key,
            sources[path],
            tuple(
                b"\n".join(lines[first - 1 : last]) for first, last in key.spans
            ),
        )

    return entries


def read_copied_sources(
    records: Sequence[Mapping[str, str]], side_root: str
) -> dict[str, str]:
    """
    Read which source the copies with each hash are of.

    The compiler hashes the path of the source, which depends on the
    `side_root`.
    """
    from compiler.resident.files import make_distinct_name

    return {
        make_distinct_name(Path(path)).partition("_")[0]: path.replace(
            side_root, ROOT, 1
        )
        for path in (record["original"] for record in records)
    }


def read_hashed_paths(records: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """
    Read the path with a hash for each source that the compiler rewrote.

    The first rewritten source of a name has none in its own path, and which
    one is the first can differ between the sides.
    """
    from compiler.resident.files import make_distinct_name

    folder = "resident/sources"
    return {
        f"{folder}/{Path(record['resident']).name}": (
            f"{folder}/{make_distinct_name(Path(record['original']))}"
        )
        for record in records
        if record["resident"] != record["original"]
    }


def read_group_key(
    path: str, entry_hashes: Mapping[str, str], sources: Mapping[str, str]
) -> GroupKey:
    """
    Read which group the file at `path` belongs to.

    The path of a copy has a hash here, even if its name has none.
    `entry_hashes` gives the hash of an **Entry** by its first digits, and
    `sources` the source by the hash of its copies.
    """
    if match := ENTRY_PATH.match(path):
        return GroupKey(ENTRY_KIND, match[2])

    if match := NESTS_PATH.match(path):
        return GroupKey(ENTRY_KIND, entry_hashes.get(match[2], match[2]))

    if match := COPY_PATH.match(path):
        return GroupKey(
            f"*{path[match.end() :]}", sources.get(match[2], match[2])
        )

    return GroupKey(path, "")


def mask_path(path: str) -> str:
    """Write the path of a generated file without its hash."""
    for pattern in (ENTRY_PATH, NESTS_PATH, COPY_PATH):
        path = pattern.sub(r"\1*", path)
    return path


def read_generated_file(
    file: Path, path: str, side_root: str, sources: Mapping[str, str]
) -> GeneratedFile:
    """Read a file, masking only where the compiler writes a hash or an ID."""
    # The sources of an application may not be UTF-8.
    text = os.fsdecode(file.read_bytes()).replace(side_root, ROOT)

    text = GRAPH_ID.sub(r"\1*", text)
    text = CONTRACT_DIGEST.sub(r"\1*", text)
    text = TRACE_STATEMENT.sub(
        lambda statement: TRACE_ID.sub('"*"', statement[0]), text
    )

    hashes: list[str] = []

    def mask_name(name: re.Match[str]) -> str:
        """Name the source of a copy, and keep any other hash apart."""
        if name[2] in sources:
            return f"{name[1]}{sources[name[2]]}"

        hashes.append(name[2])
        return f"{name[1]}*"

    for pattern in HASHED_NAMES:
        text = pattern.sub(mask_name, text)

    digest = hashlib.sha256(os.fsencode(text)).hexdigest()
    return GeneratedFile(path, digest, tuple(hashes))


def read_file_groups(side: Side) -> dict[str, list[FileGroup]]:
    """
    Read the generated files of a side, in groups by their kind.

    The groups of **Entries** follow the order of their lines.
    """
    preparation = side.preparation.resolve()

    # The export lies beside the preparation, in the report or in the cache.
    side_root = f"{preparation.parent}/"

    try:
        entries = read_entries(preparation, side_root)
        prepared = json.loads((preparation / "prepared.json").read_text())
        sources = read_copied_sources(prepared["sources"], side_root)
        hashed_paths = read_hashed_paths(prepared["sources"])
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        raise SetupError(
            f"cannot tell the generated files of {side.describe()} apart by "
            f"{ENTRIES_RECORD} and prepared.json: "
            f"{type(error).__name__}: {error}"
        ) from None

    entry_hashes = {
        folder.name[:12]: folder.name
        for folder in sorted(preparation.glob("resident/entries/*/"))
    }

    groups: dict[GroupKey, FileGroup] = {}
    for file in sorted(preparation.rglob("*")):
        if file.suffix not in GENERATED_SUFFIXES or not file.is_file():
            continue

        path = file.relative_to(preparation).as_posix()
        hashed = hashed_paths.get(path, path)
        key = read_group_key(hashed, entry_hashes, sources)
        group = groups.setdefault(
            key, FileGroup(key.identity, entries.get(key.identity), {})
        )
        group.files[mask_path(hashed)] = read_generated_file(
            file, path, side_root, sources
        )

    kinds: dict[str, list[FileGroup]] = {}
    for key, group in groups.items():
        kinds.setdefault(key.kind, []).append(group)

    for alike in kinds.values():
        alike.sort(key=lambda group: group.get_entry_key() or ())

    return kinds


class HashPairs:
    """Which hash of the base and which of the head stand for the same."""

    def __init__(self) -> None:
        # The hash of the head by that of the base, and the reverse.
        # None if it stands for nothing on the other side.
        self.now: dict[str, str | None] = {}
        self.before: dict[str, str | None] = {}

    def record(self, before: Sequence[str], now: Sequence[str]) -> bool:
        """
        Record that hashes stand for each other, in order.

        Returns whether that agrees with what was recorded before.
        It does not where a source calls another **Entry** than in the base.
        """
        return len(before) == len(now) and all(
            self.now.setdefault(old, new) == new
            and self.before.setdefault(new, old) == old
            for old, new in zip(before, now, strict=True)
        )

    def record_definitions(self, pairing: Pairing) -> None:
        """Record the hashes that the modules of **Entries** define."""
        for before, now in pairing.pairs:
            defined = now.get_defined_hashes()
            for masked, old in before.get_defined_hashes().items():
                if masked in defined:
                    self.record([old], [defined[masked]])

        for group in pairing.removed:
            for old in group.get_defined_hashes().values():
                self.now.setdefault(old, None)

        for group in pairing.added:
            for new in group.get_defined_hashes().values():
                self.before.setdefault(new, None)


class FileChanges(NamedTuple):
    """The generated files that differ, each as the report writes it."""

    # The number of files that both sides have.
    compared: int

    changed: list[str]
    removed: list[str]
    added: list[str]


def find_file_changes(base: Side, head: Side) -> FileChanges:
    """Compare the generated files of both sides."""
    before = read_file_groups(base)
    now = read_file_groups(head)

    compared = 0
    changed: list[str] = []
    removed: list[str] = []
    added: list[str] = []
    hashes = HashPairs()

    # `ENTRY_KIND` comes first, since other files use what it defines.
    for kind in sorted(before.keys() | now.keys()):
        pairing = pair_groups(kind, before.get(kind, ()), now.get(kind, ()))
        if kind == ENTRY_KIND:
            hashes.record_definitions(pairing)

        for old, new in pairing.pairs:
            for masked in sorted(old.files.keys() & new.files.keys()):
                compared += 1
                one, other = old.files[masked], new.files[masked]
                if one.digest != other.digest or not hashes.record(
                    one.hashes, other.hashes
                ):
                    paths = old.describe(one), new.describe(other)
                    changed.append(" -> ".join(dict.fromkeys(paths)))

            removed += [
                old.describe(old.files[masked])
                for masked in old.files.keys() - new.files.keys()
            ]
            added += [
                new.describe(new.files[masked])
                for masked in new.files.keys() - old.files.keys()
            ]

        for group in pairing.removed:
            removed += map(group.describe, group.files.values())
        for group in pairing.added:
            added += map(group.describe, group.files.values())

    return FileChanges(
        compared, sorted(changed), sorted(removed), sorted(added)
    )


def compare_files(base: Side, head: Side) -> None:
    """Print how many generated files differ between the sides, and which."""
    changes = find_file_changes(base, head)
    print(
        f"Generated files: {changes.compared} compared, "
        f"{len(changes.changed)} changed, "
        f"{len(changes.removed)} only in {base.label}, "
        f"{len(changes.added)} only in {head.label}"
    )
    for title, files in (
        ("changed", changes.changed),
        (f"only in {base.label}", changes.removed),
        (f"only in {head.label}", changes.added),
    ):
        if files:
            print(f"Generated files {title} ({len(files)}):")
            for file in files:
                print(f"  {file}")


def print_refusals(before: Preparation, found: Preparation) -> None:
    """Compare every refusal, even if the total for a Routine stayed put."""

    def count_refusals(side: Preparation) -> Counter[str]:
        counts: Counter[str] = Counter()
        for nest in side.yields["rejected"]:
            first, last = nest["first_line"], nest["last_line"]
            span = f" lines {first}-{last}" if first and last else ""
            counts[f"{nest['routine']}{span}: {nest['reason']}"] += 1
        return counts

    old, new = count_refusals(before), count_refusals(found)
    for action, changes in (("Removed", old - new), ("Added", new - old)):
        for message in changes.elements():
            print(f"{action} refusal: {message}")


def check(arguments: argparse.Namespace) -> int:
    """Compare the base with the chosen head; return the exit status."""
    root = find_root()
    expectations = (
        read_expectations(arguments.expectations)
        if arguments.expectations
        else []
    )
    given = read_inputs(arguments.input)
    description: Path = arguments.description
    if description.is_absolute():
        try:
            description = description.relative_to(root)
        except ValueError:
            raise SetupError(
                f"the description {description} lies outside the repository"
            ) from None

    # Its folder decides which files count for the cache.
    description = Path(os.path.normpath(description))

    base_commit = resolve_commit(root, arguments.base)
    head_commit = resolve_commit(root, arguments.head)
    label = "HEAD" if arguments.head == "HEAD" else f"Head {arguments.head}"
    print(f"Base {arguments.base}: {base_commit}")
    print(f"{label}: {head_commit}")

    report = make_report_folder(arguments.report)
    print(f"Report: {report}", flush=True)
    base = Side(f"base {arguments.base}", base_commit, report / "base")
    head = Side(label, head_commit, report / "head")
    export_commit(root, head.commit, head.export)

    try:
        use_compiler_of(root, head)
        inputs = check_description(head, description, arguments.variant, given)
        export_commit(root, base.commit, base.export)

        options = PreparationOptions(
            root,
            description,
            arguments.variant,
            inputs,
            arguments.fortran,
            arguments.jobs,
        )

        # One after the other: the machine may be shared.
        before = prepare_side(base, options)
        found = prepare_side(head, options)
        compare_files(base, head)
        status = compare_preparations(base.label, before, head.label, found)
        if expectations:
            print_refusals(before, found)
            if not check_expectations(head.preparation, expectations):
                return UNMET
        return status
    except ImportError as error:
        raise SetupError(
            f"cannot compare with the compiler of {head.describe()}: {error}"
        ) from None


def count_jobs(text: str) -> int:
    """Read `--jobs`: a count of one or more."""
    jobs = int(text)
    if jobs < 1:
        raise ValueError(text)
    return jobs


def main() -> int:
    """Run the comparison that the command line asks for."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base",
        required=True,
        metavar="REV",
        help="such as main or a commit id",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        metavar="REV",
        help="commit to compare with the base (default HEAD)",
    )
    parser.add_argument(
        "--description",
        type=Path,
        default=DESCRIPTION,
        help=f"relative to the repository; {DESCRIPTION} by default",
    )
    parser.add_argument(
        "--variant", default=VARIANT, help=f"{VARIANT} by default"
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="an input of the description; repeat for each",
    )
    parser.add_argument(
        "--jobs",
        type=count_jobs,
        default=2,
        help="entries compiled at a time in each preparation; 2 by default",
    )
    parser.add_argument(
        "--fortran",
        default="gfortran",
        help="the compiler that preprocesses the sources; gfortran by default",
    )
    parser.add_argument(
        "--expectations",
        type=Path,
        help="check the head against a TOML file",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="a new folder for the report; a new temporary one by default",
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
