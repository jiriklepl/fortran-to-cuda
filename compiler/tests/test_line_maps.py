"""
A line map follows a text through a change: each line keeps the place in the
user's sources of the line it came from.
"""

from textwrap import dedent

import pytest

from compiler.ir import FileLine
from compiler.scopes.line_maps import carry_line_map, locate_mentions

NEST = dedent("""\
    s = 0

    do i = 1, n
      s = s + x(i)
    end do

    print *, s
    """)


def _carry(before: str, after: str) -> list[int]:
    """Carry the map of ``before`` as lines 11, 12, ... of ``a.f90``."""
    line_map = [
        FileLine("a.f90", 11 + index)
        for index in range(len(before.splitlines()))
    ]
    return [place.line for place in carry_line_map(before, line_map, after)]


def test_kept_and_changed_lines_keep_their_places():
    after = NEST.replace("x(i)", "x(i) * 2")
    assert _carry(NEST, after) == [11, 12, 13, 14, 15, 16, 17]


def test_lines_written_for_one_take_its_place():
    before = "x = 0\nn = 1\n"
    after = "do i = 1, size(x)\n  x(i) = 0\nend do\nn = 1\n"
    assert _carry(before, after) == [11, 11, 11, 12]


def test_statements_split_from_shared_line_take_its_place():
    assert _carry("a = 1; b = 2\nc = 3\n", "a = 1\nb = 2\nc = 3\n") == [
        11,
        11,
        12,
    ]


def test_lines_written_around_nest_belong_to_it():
    # A switch before the nest: the blank line before it does not take them.
    after = NEST.replace(
        "do i = 1, n\n",
        "if (on) then\n  call sum_parts(s)\nelse\ndo i = 1, n\n",
    ).replace("end do\n", "end do\nend if\n")
    assert _carry(NEST, after) == [
        11,
        12,
        13,
        13,
        13,
        13,
        14,
        15,
        15,
        16,
        17,
    ]


def test_deleted_lines_leave_no_place():
    assert _carry(NEST, NEST.replace("print *, s\n", "")) == [
        11,
        12,
        13,
        14,
        15,
        16,
    ]


def test_map_of_another_text_is_refused():
    with pytest.raises(ValueError, match="line map"):
        carry_line_map("a = 1\n", (), "a = 2\n")


def test_mentions_of_lines_are_located():
    text = (
        "/work/x.f90:8 (inlined through run at /work/x.f90:3 -> f): "
        "accesses at /work/y.f90:4"
    )
    moved = locate_mentions(
        text, lambda place: FileLine(place.path + ".orig", place.line + 100)
    )
    assert moved == (
        "/work/x.f90.orig:108 (inlined through run at /work/x.f90.orig:103"
        " -> f): accesses at /work/y.f90.orig:104"
    )
