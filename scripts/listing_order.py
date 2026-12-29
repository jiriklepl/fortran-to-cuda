"""Find tests that depend on filesystem listing order."""

import ast

TEST_DIRS = ("compiler/tests/", "containers/tests/")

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


def find_lines_taking_the_first_listed(tree: ast.Module) -> list[int]:
    """
    Find the lines of a module that take the first file a directory lists.

    It finds only `next(...)` and `[0]` applied directly to a listing, also
    through `list(...)`.

    For `first = next(path.glob("*.f90"))` on line 3 of the module: `[3]`.
    """
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.expr) and _takes_the_first_listed(node)
    )
