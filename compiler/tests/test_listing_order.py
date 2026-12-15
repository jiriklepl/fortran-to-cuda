"""
The tests read the files they mean, whatever order a file system lists a
directory in.
"""

import ast
from collections import Counter
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The calls that list a directory.
_LISTING_CALLS = {"glob", "iglob", "rglob", "iterdir", "listdir", "scandir"}

# The calls that keep the order of what they are given.
_ORDER_KEEPING_CALLS = {"list", "tuple", "iter", "map", "enumerate"}


def _read_called_name(call: ast.Call) -> str | None:
    """
    Read the name of the function that a call calls: `glob` for
    `path.glob("*.f90")`.
    """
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
        name = _read_called_name(node)
        return name in _LISTING_CALLS or (
            name in _ORDER_KEEPING_CALLS
            and any(_lists_a_directory(argument) for argument in node.args)
        )

    # A list or a tuple that unpacks a listing before its other items.
    if isinstance(node, ast.List | ast.Tuple):
        return (
            bool(node.elts)
            and isinstance(node.elts[0], ast.Starred)
            and _lists_a_directory(node.elts[0].value)
        )

    # A comprehension keeps the order of the files it goes over.
    # One with a condition is let through, since the condition may fit one file
    # alone, and then the order does not matter.
    if isinstance(node, ast.ListComp | ast.GeneratorExp):
        loop, *others = node.generators
        return not others and not loop.ifs and _lists_a_directory(loop.iter)

    return False


def _find_listed_names(scope: ast.AST) -> set[str]:
    """
    Find the names that a scope binds once, to a directory listing, and
    otherwise only indexes or measures with `len`.

    Such as `files` after `files = list(path.glob("*.f90"))`.
    """
    bound, read, named = Counter[str](), Counter[str](), Counter[str]()
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _lists_a_directory(node.value)
        ):
            bound[node.targets[0].id] += 1

        # The uses that leave a list as it is: `files[0]` and `len(files)`.
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
        ):
            read[node.value.id] += 1

        if (
            isinstance(node, ast.Call)
            and _read_called_name(node) == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
        ):
            read[node.args[0].id] += 1

        # Every place that names it: a use, a binding or a parameter.
        if isinstance(node, ast.Name):
            named[node.id] += 1

        if isinstance(node, ast.arg):
            named[node.arg] += 1

    # Any other use, such as `files.sort()`, may change which file is first.
    return {
        name
        for name, count in bound.items()
        if count == 1 and named[name] == 1 + read[name]
    }


def _takes_the_first_listed(node: ast.expr, listed: set[str]) -> bool:
    """
    Tell whether an expression takes the first file that a directory lists.

    Such as `next(path.glob("*.f90"))`, `os.listdir(path)[0]`, or `files[0]`
    for a name `files` in `listed`.
    """
    if isinstance(node, ast.Call) and _read_called_name(node) == "next":
        return bool(node.args) and _lists_a_directory(node.args[0])

    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == 0
        and (
            _lists_a_directory(node.value)
            or (isinstance(node.value, ast.Name) and node.value.id in listed)
        )
    )


def find_lines_taking_the_first_listed(source: str) -> list[int]:
    """
    Find the lines on which a module takes the first file that a directory
    lists.

    For `first = next(path.glob("*.f90"))` on line 3 of the module, `[3]`.

    It misses the first file taken:
    - by a comprehension with a condition;
    - through a name that its function binds more than once, or uses
      otherwise than by an index or `len`;
    - at an index other than 0, or through a call that it does not know,
      such as `zip` or `os.walk`.

    It also finds `next(path.glob("*.f90"), None) is None`, whose answer does
    not depend on the order: `not any(path.glob("*.f90"))` asks the same.
    """
    tree = ast.parse(source)

    # Each function may bind a name apart from the others.
    scopes = [tree] + [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    lines: set[int] = set()
    for scope in scopes:
        listed = _find_listed_names(scope)
        lines.update(
            node.lineno
            for node in ast.walk(scope)
            if isinstance(node, ast.expr)
            and _takes_the_first_listed(node, listed)
        )

    return sorted(lines)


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
        f"{path.relative_to(ROOT)}:{line}"
        for directory in ("compiler/tests", "containers/tests")
        for path in sorted((ROOT / directory).rglob("*.py"))
        for line in find_lines_taking_the_first_listed(path.read_text())
    ]

    # The message names every place, where pytest would shorten a long list.
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    "source",
    [
        'next(path.glob("*.f90"))',
        "os.listdir(path)[0]",
        "list(path.iterdir())[0]",
        "next(p.name for p in path.iterdir())",
        'next(map(Path.read_text, path.glob("*.f90")))',
        "next(enumerate(path.iterdir()))",
        '[*path.glob("*.f90")][0]',
        'next(glob.iglob("*.f90"))',
    ],
)
def test_each_way_of_taking_the_first_listed_file_is_found(source):
    assert find_lines_taking_the_first_listed(source) == [1]


def test_the_first_file_is_found_through_a_name_bound_to_a_listing():
    source = dedent("""\
        files = list(path.glob("*.f90"))
        assert len(files) == 2
        first = files[0]
        """)
    assert find_lines_taking_the_first_listed(source) == [3]


def test_a_name_is_followed_in_the_function_that_binds_it():
    source = dedent("""\
        def take_listed(path):
            files = list(path.glob("*.f90"))
            return files[0]

        def take_sorted(path):
            files = sorted(path.glob("*.f90"))
            return files[0]
        """)
    assert find_lines_taking_the_first_listed(source) == [3]


@pytest.mark.parametrize(
    "source",
    [
        'sorted(path.glob("*.f90"))[0]',
        '(only,) = path.glob("*.f90")',
        'next(p for p in path.iterdir() if "kinds" in p.read_text())',
        dedent("""\
            files = list(path.glob("*.f90"))
            files.sort()
            first = files[0]
            """),
        dedent("""\
            files = list(path.glob("*.f90"))
            files = sorted(files)
            first = files[0]
            """),
    ],
    ids=[
        "sorted",
        "the only match",
        "a condition",
        "sorted in place",
        "bound again",
    ],
)
def test_a_listing_that_is_sorted_unpacked_or_filtered_is_let_through(source):
    assert find_lines_taking_the_first_listed(source) == []
