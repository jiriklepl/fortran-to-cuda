"""
The tests read the files they mean, whatever order a file system lists a
directory in.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The calls that list a directory, in the order its file system keeps.
_LISTINGS = {"glob", "rglob", "iterdir", "listdir", "scandir"}

# The calls that keep the order of what they are given.
_KEEPING_ORDER = {"list", "tuple", "iter"}


def _name_called(call: ast.Call) -> str | None:
    """Name the function that a call calls: `glob` for `path.glob("*.f90")`."""
    function = call.func
    if isinstance(function, ast.Attribute):
        return function.attr

    if isinstance(function, ast.Name):
        return function.id

    return None


def _lists_a_directory(node: ast.expr) -> bool:
    """
    Tell whether an expression gives the files of a directory in the order
    listed.

    Such as `path.glob("*.f90")`, `list(path.iterdir())` or
    `(p.name for p in path.iterdir())`.
    """
    if isinstance(node, ast.Call):
        name = _name_called(node)
        return name in _LISTINGS or (
            name in _KEEPING_ORDER
            and len(node.args) == 1
            and _lists_a_directory(node.args[0])
        )

    # A comprehension keeps the order of the files it goes over.
    # One with a condition picks files by what they are instead, such as
    # `(p for p in path.iterdir() if "kinds" in p.read_text())`.
    if isinstance(node, ast.ListComp | ast.GeneratorExp):
        loop, *others = node.generators
        return not others and not loop.ifs and _lists_a_directory(loop.iter)

    return False


def _takes_the_first_listed(node: ast.expr) -> bool:
    """
    Tell whether an expression takes the first file that a directory lists.

    Such as `next(path.glob("*.f90"))` or `os.listdir(path)[0]`.
    """
    if isinstance(node, ast.Call) and _name_called(node) == "next":
        return bool(node.args) and _lists_a_directory(node.args[0])

    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == 0
        and _lists_a_directory(node.value)
    )


def test_no_test_takes_the_first_file_that_a_directory_lists():
    # Which file a directory lists first is up to its file system, so it
    # differs from one host to another.
    # ext4 orders the names by a hash seeded once per file system.
    # A tmpfs lists the newest file first: to try that order, give pytest a
    # `--basetemp` under /dev/shm.
    #
    # Read the file that a report names, unpack the only match with
    # `(path,) = directory.glob(...)`, or sort the listing.
    found = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for directory in ("compiler/tests", "containers/tests")
        for path in sorted((ROOT / directory).rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.expr) and _takes_the_first_listed(node)
    ]

    # Each place, also where pytest shortens a list it compares.
    assert not found, "\n".join(found)
