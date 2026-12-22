"""
Where each line of a text that preparation made stands in the user's sources.

Preparation reads the user's sources through copies: what the preprocessor
printed, and the texts that passes make of it. A ``LineMap`` gives each line of
such a copy the file and line it came from, so that what the preparation
reports names the user's sources: a line inside an included file names that
file.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher

from compiler.ir import FileLine

# The file and line in the user's sources of each line of a text, the first line
# first.
type LineMap = tuple[FileLine, ...]

# A line of a file as a message names it, such as ``/work/flow.f90:12``.
_MENTION = re.compile(r"(/[^\s:()]+):(\d+)")


def make_line_map(path: str, count: int) -> LineMap:
    """Make the map of a text of ``count`` lines that is the file ``path``."""
    return tuple(FileLine(path, line) for line in range(1, count + 1))


def carry_line_map[Place](
    before: str, line_map: Sequence[Place], after: str
) -> tuple[Place, ...]:
    """
    Carry the line map of a text over to the text that a change made of it.

    The map gives each line of ``before`` a place: where it stands in the
    user's sources (a ``LineMap``), or any other, such as the line of the text
    that a pass was given.

    A line that the change kept keeps its place. A line that replaced others
    takes the place of the one it stands for, or of the last of them where
    more lines replaced fewer: the lines that an array assignment becomes
    take the line of the assignment. An inserted line takes the place of the
    nearest line around it that is not blank, the one after it first: what a
    pass writes before a nest, or after its end, belongs to the nest.

    Raises ``ValueError`` where ``line_map`` is not one place per line of
    ``before``.
    """
    old, new = before.splitlines(), after.splitlines()
    if len(old) != len(line_map):
        raise ValueError(
            f"a line map of {len(line_map)} lines for a text of {len(old)}"
        )

    # The lines that a change leaves at the start and at the end, compared
    # once.
    shortest = min(len(old), len(new))
    head = 0
    while head < shortest and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < shortest - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1

    carried: list[Place] = list(line_map[:head])
    matcher = SequenceMatcher(
        None, old[head : len(old) - tail], new[head : len(new) - tail]
    )
    for tag, first, last, new_first, new_last in matcher.get_opcodes():
        first, last = first + head, last + head
        count = new_last - new_first
        if tag == "equal":
            carried += line_map[first:last]
        elif tag == "replace":
            carried += [
                line_map[first + min(index, last - first - 1)]
                for index in range(count)
            ]
        elif tag == "insert":
            carried += [_find_neighbour(old, line_map, first)] * count
    carried += line_map[len(old) - tail :]
    return tuple(carried)


def _find_neighbour[Place](
    lines: Sequence[str], line_map: Sequence[Place], place: int
) -> Place:
    """
    Find the place of the line that lines inserted before ``lines[place]``
    belong to: the one after them or the one before them, whichever is not
    blank, the one after them first.
    """
    around = [index for index in (place, place - 1) if 0 <= index < len(lines)]
    if not around:
        raise ValueError("lines inserted into an empty text have no place")

    chosen = next(
        (index for index in around if lines[index].strip()), around[0]
    )
    return line_map[chosen]


def locate_mentions(text: str, locate: Callable[[FileLine], FileLine]) -> str:
    """
    Write each line of a file that ``text`` names, such as ``/work/a.f90:12``,
    as ``locate`` places it.
    """

    def place(match: re.Match[str]) -> str:
        found = locate(FileLine(match[1], int(match[2])))
        return f"{found.path}:{found.line}"

    return _MENTION.sub(place, text)
