"""
No test takes the first file a directory lists, as
`next(path.glob("*.f90"))` does.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The names of the functions and methods that list a directory.
# A call counts by its name, so `os.listdir(path)`, `path.glob("*.f90")` and
# `glob.glob("*.f90")` all count.
_LISTING_CALLS = {"glob", "rglob", "iterdir", "listdir", "scandir"}


def _lists_a_directory(node: ast.expr) -> bool:
    """Tell whether an expression lists a directory, as `path.iterdir()`."""
    match node:
        case ast.Call(func=ast.Name(id="list"), args=[listing]):
            return _lists_a_directory(listing)
        case ast.Call(func=ast.Attribute(attr=name) | ast.Name(id=name)):
            return name in _LISTING_CALLS

    return False


def _takes_the_first_listed(node: ast.expr) -> bool:
    """Tell whether an expression takes the first file a directory lists."""
    match node:
        case ast.Call(func=ast.Name(id="next"), args=[listing, *_]):
            return _lists_a_directory(listing)
        case ast.Subscript(value=listing, slice=ast.Constant(value=0)):
            return _lists_a_directory(listing)

    return False


def find_lines_taking_the_first_listed(source: str) -> list[int]:
    """
    Find the lines of a module that take the first file a directory lists.

    It finds only `next(...)` and `[0]` applied directly to a listing, also
    through `list(...)`.

    For `first = next(path.glob("*.f90"))` on line 3 of the module: `[3]`.
    """
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.expr) and _takes_the_first_listed(node)
    )


def test_no_test_takes_the_first_file_that_a_directory_lists():
    # Which file a directory lists first is up to its file system, so it differs
    # from one host to another.
    #
    # Read an **Entry**'s source with `read_entry_source`, unpack the only match
    # with `(path,) = directory.glob(...)`, or sort the listing.
    found = [
        f"{path.relative_to(ROOT)}:{line}"
        for directory in ("compiler/tests", "containers/tests")
        for path in sorted((ROOT / directory).rglob("*.py"))
        for line in find_lines_taking_the_first_listed(path.read_text())
    ]

    # The message names every place, where pytest would shorten a long list.
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ('next(path.glob("*.f90"))', [1]),
        ("os.listdir(path)[0]", [1]),
        ("list(path.iterdir())[0]", [1]),
        ('sorted(path.glob("*.f90"))[0]', []),
        ('(only,) = path.glob("*.f90")', []),
    ],
)
def test_only_the_first_file_taken_directly_from_a_listing_is_found(
    source, lines
):
    assert find_lines_taking_the_first_listed(source) == lines
