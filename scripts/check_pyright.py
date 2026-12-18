"""
Find the pyright errors that a change adds to the compiler modules it touches.

Run it from the repository, with a base revision such as `main`:

python scripts/check_pyright.py main

It checks the modules under `compiler/` whose file differs between the base and
the working folder, committed or not, and the new ones not yet added to git.
A module that a change renames is compared with its old file.
A module that the change leaves alone is not checked,
even when a change elsewhere gives it an error.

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
import io
import json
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

# The modules the check compares, and the files of its settings.
MODULES = "compiler"
SETTINGS = ("pyproject.toml", "typings")

# The group of `pyproject.toml` that pins pyright and what it reads.
TYPING_GROUP = "typing"

# The exit status when the comparison could not run.
SETUP_FAILURE = 2


class SetupError(Exception):
    """The comparison cannot run, for the reason the message gives."""


class Change(NamedTuple):
    """A module that differs between the base and the working folder."""

    # Relative to the repository, such as `compiler/ir/nodes.py`.
    # None for a module the base does not have.
    base_path: str | None

    # None for a module the working folder no longer has.
    path: str | None


class Diagnostic(NamedTuple):
    """An error that pyright reported."""

    # The module's path relative to the repository.
    path: str

    # Counted from 1.
    line: int
    column: int

    message: str

    # Such as `reportReturnType`; empty for a syntax error.
    rule: str

    def format(self) -> str:
        """Write the error as `path:line:column: message [rule]`."""
        message = self.message.replace("\n", "\n    ")
        rule = f" [{self.rule}]" if self.rule else ""
        return f"{self.path}:{self.line}:{self.column}: {message}{rule}"


class Comparison(NamedTuple):
    """The errors of the working folder, split by whether the base has them."""

    existing: list[Diagnostic]
    new: list[Diagnostic]

    # The number of the base's errors that the working folder no longer has.
    fixed: int


def run_git(root: Path, *arguments: str) -> str:
    """Run git in `root` and return what it printed."""
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SetupError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )
    return result.stdout


def find_root() -> Path:
    """Find the top folder of the repository that holds the working folder."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SetupError("run it from inside the repository")
    return Path(result.stdout.strip())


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
    """Check that this Python has the typing group at its pinned versions."""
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
            f"install --group {TYPING_GROUP}`, as README.md describes."
        )


def resolve_base(root: Path, base: str) -> str:
    """Return the id of the commit that `base` names."""
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet"]
        + [f"{base}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SetupError(
            f"this repository has no commit `{base}`; "
            "fetch it first, such as with `git fetch origin main`"
        )
    return result.stdout.strip()


def list_changes(root: Path, base: str) -> list[Change]:
    """List the modules that differ between `base` and the working folder."""
    fields = run_git(
        root, "diff", "--name-status", "-z", "-M", base, "--", MODULES
    ).split("\0")
    changes: list[Change] = []
    while len(fields) > 1:
        status = fields.pop(0)
        if status.startswith(("R", "C")):
            old, new = fields.pop(0), fields.pop(0)
            changes.append(Change(old if status[0] == "R" else None, new))
        else:
            path = fields.pop(0)
            changes.append(
                Change(
                    None if status == "A" else path,
                    None if status == "D" else path,
                )
            )

    untracked = run_git(
        root, "ls-files", "--others", "--exclude-standard", "-z", "--", MODULES
    ).split("\0")
    changes += [Change(None, path) for path in untracked if path]

    # A file renamed from or to another kind of file is a module on one side.
    modules = [
        Change(
            *(
                path if path is not None and path.endswith(".py") else None
                for path in change
            )
        )
        for change in changes
    ]
    return [change for change in modules if change != Change(None, None)]


def is_module(path: str) -> bool:
    """Whether pyright reads the file at `path`, such as `compiler/ir.py`."""
    return path.endswith((".py", ".pyi"))


def export_base(root: Path, base: str, folder: Path) -> None:
    """Write the base's modules to `folder`."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", base, MODULES],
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


def export_working_folder(root: Path, folder: Path) -> None:
    """Write the working folder's modules, added to git or not, to `folder`."""
    paths = run_git(
        root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
    ).split("\0")
    for path in paths:
        if path.startswith(f"{MODULES}/") and is_module(path):
            source = root / path
            if source.is_file():
                target = folder / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


def copy_settings(root: Path, folder: Path) -> None:
    """Copy the working folder's pyright settings and stubs to `folder`."""
    for name in SETTINGS:
        source = root / name
        if source.is_dir():
            shutil.copytree(source, folder / name)
        elif source.is_file():
            shutil.copyfile(source, folder / name)


def run_pyright(folder: Path, paths: list[str], label: str) -> list[Diagnostic]:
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
        report = json.loads(result.stdout) if result.returncode <= 1 else None
    except json.JSONDecodeError:
        report = None
    if report is None:
        output = (result.stderr + result.stdout).strip()
        raise SetupError(
            f"pyright failed on the {label} with exit status "
            f"{result.returncode}:\n{output}"
        )

    return [
        read_diagnostic(diagnostic, folder)
        for diagnostic in report["generalDiagnostics"]
        if diagnostic["severity"] == "error"
    ]


def read_diagnostic(diagnostic: dict[str, Any], folder: Path) -> Diagnostic:
    """Read a diagnostic of pyright's JSON report on the modules in `folder`."""
    path = Path(diagnostic["file"]).resolve().relative_to(folder.resolve())
    start = diagnostic["range"]["start"]
    return Diagnostic(
        path=path.as_posix(),
        line=start["line"] + 1,
        column=start["character"] + 1,
        message=diagnostic["message"],
        rule=diagnostic.get("rule", ""),
    )


def compare(
    changes: list[Change],
    base_errors: list[Diagnostic],
    errors: list[Diagnostic],
) -> Comparison:
    """Split the working folder's errors by whether the base has them."""
    new_paths = {
        change.base_path: change.path
        for change in changes
        if change.base_path is not None
    }
    remaining = Counter(
        (new_paths[error.path], error.message, error.rule)
        for error in base_errors
    )

    existing: list[Diagnostic] = []
    new: list[Diagnostic] = []
    for error in sorted(errors, key=lambda error: (error.path, error.line)):
        key = (error.path, error.message, error.rule)
        if remaining[key] > 0:
            remaining[key] -= 1
            existing.append(error)
        else:
            new.append(error)

    return Comparison(existing, new, fixed=remaining.total())


def report(comparison: Comparison, modules: int, base: str) -> None:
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

    counts = (
        f"{len(comparison.existing)} existing, {comparison.fixed} fixed, "
        f"in {modules} changed module{'s' if modules != 1 else ''}"
    )
    if comparison.new:
        errors = "error" if len(comparison.new) == 1 else "errors"
        print(f"{len(comparison.new)} new {errors} since {base} ({counts}).")
    else:
        print(f"No new errors since {base} ({counts}).")


def check(base: str) -> int:
    """Compare the working folder with `base`; return the exit status."""
    root = find_root()
    commit = resolve_base(root, base)
    check_requirements(root)

    changes = list_changes(root, commit)
    paths = [change.path for change in changes if change.path is not None]
    if not paths:
        print(f"No changed compiler module since {base}.")
        return 0

    with tempfile.TemporaryDirectory(prefix="check-pyright.") as temporary:
        base_folder = Path(temporary) / "base"
        folder = Path(temporary) / "working"
        export_base(root, commit, base_folder)
        export_working_folder(root, folder)
        for target in (base_folder, folder):
            copy_settings(root, target)

        base_paths = [
            change.base_path
            for change in changes
            if change.base_path is not None and change.path is not None
        ]
        base_errors = run_pyright(base_folder, base_paths, f"base {base}")
        errors = run_pyright(folder, paths, "working folder")

    comparison = compare(changes, base_errors, errors)
    report(comparison, len(paths), base)
    return 1 if comparison.new else 0


def main() -> int:
    """Run the check on the base named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("base", help="such as main or a commit id")
    base: str = parser.parse_args().base

    try:
        return check(base)
    except SetupError as error:
        print(
            f"check_pyright: could not compare with {base}: {error}",
            file=sys.stderr,
        )
        return SETUP_FAILURE


if __name__ == "__main__":
    sys.exit(main())
