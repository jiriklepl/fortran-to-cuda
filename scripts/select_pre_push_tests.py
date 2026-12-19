"""
Select compiler test modules to run for changed `compiler/tests/test_*.py` files.

The pre-push hook calls this script on the exported commit's `compiler/tests`
directory. It exits with 0 and prints sorted test paths when narrowing succeeds,
or exits with 2 when the hook should run the full suite instead.
"""

import ast
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

PACKAGE_PREFIX = "compiler.tests."


class Selection(NamedTuple):
    """Result of narrowing changed compiler test modules."""

    full_suite: bool
    targets: tuple[str, ...]


def read_imported_modules(tree: ast.AST) -> set[str] | None:
    """
    Read sibling module stems under `compiler/tests` imported by `tree`.

    Returns None when a star import makes the imported module set unknown.
    """
    imported: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE_PREFIX):
                    rest = alias.name.removeprefix(PACKAGE_PREFIX)
                    imported.add(rest.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module == "compiler.tests":
                    for alias in node.names:
                        if alias.name == "*":
                            return None
                        imported.add(alias.name)
                elif node.module and node.module.startswith(PACKAGE_PREFIX):
                    rest = node.module.removeprefix(PACKAGE_PREFIX)
                    imported.add(rest.split(".", 1)[0])
            elif node.level == 1:
                if node.module is None:
                    for alias in node.names:
                        if alias.name == "*":
                            return None
                        imported.add(alias.name)
                else:
                    imported.add(node.module.split(".", 1)[0])

    return imported


def select_compiler_tests(
    tests_dir: Path, changed_paths: Iterable[str]
) -> Selection:
    """Select changed test modules and their importers from `tests_dir`."""
    if not tests_dir.is_dir():
        return Selection(full_suite=False, targets=())

    existing_test_stems: set[str] = set()
    non_test_stems: set[str] = set()
    importers: dict[str, set[str]] = defaultdict(set)

    for entry in tests_dir.iterdir():
        if not (entry.is_file() and entry.suffix == ".py"):
            continue
        if entry.name.startswith("test_"):
            existing_test_stems.add(entry.stem)
        else:
            non_test_stems.add(entry.stem)
        try:
            source = entry.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError):
            return Selection(full_suite=True, targets=())
        imported = read_imported_modules(tree)
        if imported is None:
            return Selection(full_suite=True, targets=())
        for target in imported:
            importers[target].add(entry.stem)

    visited = {Path(path).stem for path in changed_paths}
    queue = list(visited)
    while queue:
        stem = queue.pop()
        for importer in importers[stem]:
            if importer in non_test_stems:
                return Selection(full_suite=True, targets=())
            if importer not in visited:
                visited.add(importer)
                queue.append(importer)

    targets = tuple(
        sorted(
            f"compiler/tests/{stem}.py"
            for stem in visited
            if stem in existing_test_stems
        )
    )
    return Selection(full_suite=False, targets=targets)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run selection from the command line.

    Usage: `select_pre_push_tests.py <tests_dir> <changed_path> ...`
    Prints sorted target paths and exits 0, or exits 2 for a full suite run.
    """
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print(
            "usage: select_pre_push_tests.py <tests_dir> <changed_path> ...",
            file=sys.stderr,
        )
        return 1

    selection = select_compiler_tests(Path(args[0]), args[1:])
    if selection.full_suite:
        return 2

    for target in selection.targets:
        print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
