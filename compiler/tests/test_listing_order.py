"""
No test takes the first file a directory lists, as
`next(path.glob("*.f90"))` does.
"""

import ast
from pathlib import Path

import pytest

from scripts.listing_order import TEST_DIRS, find_lines_taking_the_first_listed

ROOT = Path(__file__).resolve().parents[2]


def test_no_test_takes_first_file_that_directory_lists():
    # Which file a directory lists first is up to its file system, so it differs
    # from one host to another.
    #
    # Read an **Entry**'s source with `read_entry_source`, unpack the only match
    # with `(path,) = directory.glob(...)`, or sort the listing.
    found = [
        f"{path.relative_to(ROOT)}:{line}"
        for directory in TEST_DIRS
        for path in sorted((ROOT / directory).rglob("*.py"))
        for line in find_lines_taking_the_first_listed(
            ast.parse(path.read_text())
        )
    ]

    # The message names every place, where pytest would shorten a long list.
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ('next(path.glob("*.f90"))', [1]),
        ("os.listdir(path)[0]", [1]),
        ("list(path.iterdir())[0]", [1]),
        ('next(rglob("*.f90"), None)', [1]),
        ("next(os.scandir(path))", [1]),
        ("files = os.listdir(path)\nfiles[0]", []),
        ('sorted(path.glob("*.f90"))[0]', []),
        ('(only,) = path.glob("*.f90")', []),
    ],
)
def test_only_first_file_taken_directly_from_listing_is_found(source, lines):
    assert find_lines_taking_the_first_listed(ast.parse(source)) == lines
