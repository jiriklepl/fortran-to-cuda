"""
Find the pyright errors that a change adds to the compiler modules it touches.

Run it from the repository, with a base revision such as `main`:

python scripts/check_pyright.py main

It compares with the merge base of the base and `HEAD`,
so commits that the base gained after the change left it do not count.
With `--exact`, it compares with the base itself.

It checks the modules under `compiler/`, `.py` and `.pyi`, that a change
touches:
- those whose file differs between the base and the working folder,
  whether the change is committed, added to git or neither;
- those that import one of them directly, such as `from compiler.ir import x`
  for a change to `compiler/ir/__init__.py` or `compiler/ir/x.py`.
A module that a change renames is compared with its old file.
Other modules are not checked.

It runs pyright twice, on the base's modules and on the working folder's.
Both runs use the settings of the working folder: the `[tool.pyright]` table
of `pyproject.toml` and the stubs under `typings/`, so a base older than this
script compares the same way.
Both run pyright from the Python that runs this script.
That Python must have the `typing` group of `pyproject.toml` installed,
at the versions it pins.

An error counts as existing when the base has it in the same module with the
same message, at any line.
When a module has more of one error than the base has,
its later ones count as new.

It prints the existing errors, then the new ones, then a summary.
It exits with 0 when no error is new, with 1 when some are,
and with 2 when the comparison could not run, saying why.
"""

import argparse
import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple

# The folder of the modules the check compares, and the files of its settings.
MODULES_FOLDER = "compiler"
SETTINGS = ("pyproject.toml", "typings")

# The group of `pyproject.toml` that pins pyright and what it reads.
TYPING_GROUP = "typing"

# The exit status when the comparison could not run.
SETUP_FAILURE = 2


class SetupError(Exception):
    """The comparison cannot run, for the reason the message gives."""


class Base(NamedTuple):
    """The commit that the working folder is compared with."""

    commit: str

    # How the output names it, such as `merge base with main (a1b2c3d)`.
    label: str


class Change(NamedTuple):
    """A module that the change touches."""

    # Relative to the repository, such as `compiler/ir/nodes.py`.
    # None for a module the base does not have.
    base_path: str | None

    # None for a module the working folder no longer has.
    path: str | None


class ErrorKey(NamedTuple):
    """What an error of one revision matches in the other: all but its place."""

    path: str
    message: str
    rule: str


class ReportedError(NamedTuple):
    """An error that pyright reported."""

    # The module's path relative to the repository.
    path: str

    # Counted from 1.
    line: int
    column: int

    message: str

    # Such as `reportReturnType`; empty for a syntax error.
    rule: str

    def make_key(self, path: str) -> ErrorKey:
        """Make the key of the error, for its module at `path`."""
        return ErrorKey(path, self.message, self.rule)

    def format(self) -> str:
        """Write the error as `path:line:column: message [rule]`."""
        message = self.message.replace("\n", "\n    ")
        rule = f" [{self.rule}]" if self.rule else ""
        return f"{self.path}:{self.line}:{self.column}: {message}{rule}"


class Comparison(NamedTuple):
    """The errors of the working folder, split by whether the base has them."""

    existing: list[ReportedError]
    new: list[ReportedError]

    # The number of the base's errors that the working folder no longer has.
    fixed: int


def run_git(root: Path, *arguments: str, index: Path | None = None) -> str:
    """Run git in `root`, on the index at `index` if given; return output."""
    environment = dict(os.environ)
    if index is not None:
        environment["GIT_INDEX_FILE"] = str(index)

    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    if result.returncode != 0:
        raise SetupError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )
    return result.stdout


def find_root() -> Path:
    """Find the top folder of the repository that holds the working folder."""
    try:
        return Path(run_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    except SetupError:
        raise SetupError("run it from inside the repository") from None


def list_requirements(groups: dict[str, Any], group: str) -> list[str]:
    """
    List the requirements of a dependency group, with those of its includes.

    For `typing = [{ include-group = "compiler" }, "pyright==1.1.414"]`,
    the requirements of `compiler`, then `pyright==1.1.414`.
    """
    requirements: list[str] = []
    for requirement in groups[group]:
        if isinstance(requirement, dict):
            requirements += list_requirements(
                groups, requirement["include-group"]
            )
        else:
            requirements.append(requirement)
    return requirements


def check_requirements(root: Path) -> None:
    """Stop unless this Python has the typing group at its pinned versions."""
    with open(root / "pyproject.toml", "rb") as file:
        groups = tomllib.load(file).get("dependency-groups", {})

    if TYPING_GROUP not in groups:
        raise SetupError(
            f"pyproject.toml has no dependency group `{TYPING_GROUP}`"
        )

    problems: list[str] = []
    for requirement in list_requirements(groups, TYPING_GROUP):
        package, _, pinned = requirement.partition("==")
        name = package.split("[")[0].strip()
        pinned = pinned.strip()
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} is not installed")
            continue

        if pinned and installed != pinned:
            problems.append(
                f"{name} {installed} is installed, "
                f"but pyproject.toml pins {pinned}"
            )

    if problems:
        raise SetupError(
            f"{'; '.join(problems)}, for {sys.executable}.\n"
            f"Install the pinned versions with `{sys.executable} -m pip "
            f"install --group {TYPING_GROUP}`."
        )


def resolve_base(root: Path, base: str, *, exact: bool) -> Base:
    """
    Find the commit to compare with.

    It is the merge base of `base` and `HEAD`, or with `exact`, `base` itself.
    """
    try:
        commit = run_git(root, "rev-parse", "--verify", f"{base}^{{commit}}")
    except SetupError:
        raise SetupError(
            f"this repository has no commit `{base}`; "
            "fetch it first, such as with `git fetch origin main`"
        ) from None
    if exact:
        return Base(commit.strip(), base)

    try:
        run_git(root, "rev-parse", "--verify", "HEAD^{commit}")
    except SetupError:
        raise SetupError(
            "HEAD has no commit yet, so it has no merge base with "
            f"`{base}`; commit first, or pass --exact"
        ) from None

    # Of several merge bases, which a criss-cross merge makes, it takes any.
    try:
        merge_base = run_git(root, "merge-base", base, "HEAD").strip()
    except SetupError:
        raise SetupError(
            f"`{base}` and HEAD have no common ancestor; in a shallow clone, "
            "fetch the whole history, such as with `git fetch --unshallow`"
        ) from None

    short_id = run_git(root, "rev-parse", "--short", merge_base).strip()
    return Base(merge_base, f"merge base with {base} ({short_id})")


def is_module(path: str | None) -> bool:
    """Whether pyright reads the file at `path`, such as `compiler/ir.py`."""
    return path is not None and path.endswith((".py", ".pyi"))


def stage_working_folder(root: Path, index: Path) -> None:
    """
    Write an index at `index` that holds the working folder's modules.

    It is the repository's index with every change under `compiler/` added,
    so that git pairs a renamed module with its old file,
    whether the rename was added to git or not.
    """
    repository_index = (
        root / run_git(root, "rev-parse", "--git-path", "index").strip()
    )
    if repository_index.is_file():
        shutil.copyfile(repository_index, index)

    run_git(root, "add", "--all", "--", MODULES_FOLDER, index=index)


def list_changes(root: Path, base: str, index: Path) -> list[Change]:
    """List the modules that differ between `base` and the index at `index`."""
    fields = run_git(
        root,
        "diff",
        "--cached",
        "--name-status",
        "-z",
        "--find-renames",
        "--no-ext-diff",
        base,
        "--",
        MODULES_FOLDER,
        index=index,
    ).split("\0")

    changes: list[Change] = []
    while len(fields) > 1:
        status = fields.pop(0)
        if status.startswith("R"):
            changes.append(Change(fields.pop(0), fields.pop(0)))
        elif status.startswith("C"):
            # Git's setting `diff.renames = copies` also finds copies.
            fields.pop(0)
            changes.append(Change(None, fields.pop(0)))
        else:
            path = fields.pop(0)
            changes.append(
                Change(
                    base_path=None if status == "A" else path,
                    path=None if status == "D" else path,
                )
            )

    # A file renamed from or to another kind of file is a module on one side.
    modules = [
        Change(
            base_path=change.base_path if is_module(change.base_path) else None,
            path=change.path if is_module(change.path) else None,
        )
        for change in changes
    ]
    return [change for change in modules if change != Change(None, None)]


def export_base(root: Path, base: str, folder: Path) -> None:
    """Write the base's modules to `folder`."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", base]
        + [MODULES_FOLDER],
        capture_output=True,
        check=False,
    )

    if archive.returncode != 0:
        raise SetupError(
            f"could not export {base}: {archive.stderr.decode().strip()}"
        )

    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        members = [member for member in tar if is_module(member.name)]
        tar.extractall(folder, members=members, filter="data")


def export_working_folder(root: Path, index: Path, folder: Path) -> None:
    """Write the modules of the index at `index` to `folder`, from the files."""
    paths = run_git(
        root, "ls-files", "-z", "--", MODULES_FOLDER, index=index
    ).split("\0")
    for path in paths:
        if is_module(path):
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, target)


def find_module_name(path: str) -> str:
    """
    Find the name that imports the module at `path`.

    For `compiler/ir/nodes.py`, `compiler.ir.nodes`;
    for `compiler/ir/__init__.py`, `compiler.ir`.
    """
    parts = list(Path(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def list_imported_names(path: str, text: str) -> set[str]:
    """
    List what the module at `path` imports, as modules or as their members.

    For `from compiler.ir import nodes, Expr`:
    `compiler.ir`, `compiler.ir.nodes` and `compiler.ir.Expr`.
    A module pyright cannot read imports nothing.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()

    # The package that a relative import starts from.
    package = find_module_name(path).split(".")
    if not path.endswith(("__init__.py", "__init__.pyi")):
        package.pop()

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            parts = (
                package[: len(package) - node.level + 1] if node.level else []
            )
            module = ".".join(parts + ([node.module] if node.module else []))
            names.add(module)
            names |= {f"{module}.{alias.name}" for alias in node.names}
    return names


def list_importers(folder: Path, changes: list[Change]) -> list[Change]:
    """List the unchanged modules in `folder` that import a changed one."""
    changed_names = {
        find_module_name(path)
        for change in changes
        for path in (change.base_path, change.path)
        if path is not None
    }
    changed_paths = {change.path for change in changes}

    importers: list[Change] = []
    for file in sorted((folder / MODULES_FOLDER).rglob("*.py*")):
        path = file.relative_to(folder).as_posix()
        if not is_module(path) or path in changed_paths:
            continue

        if list_imported_names(path, file.read_text()) & changed_names:
            importers.append(Change(path, path))
    return importers


def copy_settings(root: Path, folder: Path) -> None:
    """Copy the working folder's pyright settings and stubs to `folder`."""
    for name in SETTINGS:
        source = root / name
        if source.is_dir():
            shutil.copytree(source, folder / name)
        elif source.is_file():
            shutil.copyfile(source, folder / name)


def run_pyright(
    folder: Path, paths: list[str], label: str
) -> list[ReportedError]:
    """Run pyright on the modules at `paths` in `folder`; return its errors."""
    if not paths:
        return []

    result = subprocess.run(
        [sys.executable, "-m", "pyright", "--outputjson"]
        + ["--pythonpath", sys.executable, "--project", str(folder)]
        + paths,
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )

    # pyright exits with 1 when it finds errors, and above 1 when it fails.
    try:
        output = json.loads(result.stdout) if result.returncode <= 1 else None
    except json.JSONDecodeError:
        output = None

    if output is None:
        printed = (result.stderr + result.stdout).strip()
        raise SetupError(
            f"pyright failed on the {label} with exit status "
            f"{result.returncode}:\n{printed}"
        )

    return [
        read_error(diagnostic, folder)
        for diagnostic in output["generalDiagnostics"]
        if diagnostic["severity"] == "error"
    ]


def read_error(diagnostic: dict[str, Any], folder: Path) -> ReportedError:
    """Read an error of pyright's JSON output on the modules in `folder`."""
    path = Path(diagnostic["file"]).resolve().relative_to(folder.resolve())
    start = diagnostic["range"]["start"]
    return ReportedError(
        path=path.as_posix(),
        line=start["line"] + 1,
        column=start["character"] + 1,
        message=diagnostic["message"],
        rule=diagnostic.get("rule", ""),
    )


def compare(
    changes: list[Change],
    base_errors: list[ReportedError],
    errors: list[ReportedError],
) -> Comparison:
    """Split the working folder's errors by whether the base has them."""
    paths = {
        change.base_path: change.path
        for change in changes
        if change.base_path is not None and change.path is not None
    }
    remaining = Counter(
        error.make_key(paths[error.path]) for error in base_errors
    )

    existing: list[ReportedError] = []
    new: list[ReportedError] = []
    for error in sorted(errors, key=lambda error: (error.path, error.line)):
        key = error.make_key(error.path)
        if remaining[key] > 0:
            remaining[key] -= 1
            existing.append(error)
        else:
            new.append(error)

    return Comparison(existing, new, fixed=remaining.total())


def report(comparison: Comparison, modules: int, base: Base) -> None:
    """Print the existing errors, the new ones and a summary."""
    for title, errors in (
        ("Existing errors", comparison.existing),
        ("New errors", comparison.new),
    ):
        if errors:
            print(f"{title} ({len(errors)}):")
            for error in errors:
                print(f"  {error.format()}")
            print()

    print(
        f"New errors since {base.label}: {len(comparison.new)}; "
        f"existing: {len(comparison.existing)}, fixed: {comparison.fixed}, "
        f"modules checked: {modules}."
    )


def check(base: str, *, exact: bool = False) -> int:
    """
    Compare the working folder with `base`; return the exit status.

    It compares with the merge base of `base` and `HEAD`,
    or with `exact`, with `base` itself.
    """
    root = find_root()
    resolved = resolve_base(root, base, exact=exact)
    check_requirements(root)

    with tempfile.TemporaryDirectory(prefix="check-pyright.") as temporary:
        index = Path(temporary) / "index"
        stage_working_folder(root, index)
        changes = list_changes(root, resolved.commit, index)
        if not any(change.path is not None for change in changes):
            print(f"No changed compiler module since {resolved.label}.")
            return 0

        base_folder = Path(temporary) / "base"
        working_folder = Path(temporary) / "working"
        export_base(root, resolved.commit, base_folder)
        export_working_folder(root, index, working_folder)
        for folder in (base_folder, working_folder):
            copy_settings(root, folder)

        changes += list_importers(working_folder, changes)
        checked = [change for change in changes if change.path is not None]
        base_errors = run_pyright(
            base_folder,
            [change.base_path for change in checked if change.base_path],
            f"base, {resolved.label},",
        )
        errors = run_pyright(
            working_folder,
            [change.path for change in checked if change.path],
            "working folder",
        )

    comparison = compare(changes, base_errors, errors)
    report(comparison, len(checked), resolved)
    return 1 if comparison.new else 0


def main() -> int:
    """Run the check on the base named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("base", help="such as main or a commit id")
    parser.add_argument(
        "--exact",
        action="store_true",
        help="compare with the base itself, not its merge base with HEAD",
    )
    arguments = parser.parse_args()
    base: str = arguments.base

    try:
        return check(base, exact=arguments.exact)
    except SetupError as error:
        print(
            f"check_pyright: could not compare with {base}: {error}",
            file=sys.stderr,
        )
        return SETUP_FAILURE


if __name__ == "__main__":
    sys.exit(main())
