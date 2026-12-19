"""
OpenMP directives of free-form sources, as text: the lines of a directive
joined, its tokens, and its parts.

``!$omp parallel do &`` and ``!$omp& private(k)`` make the directive
`` parallel do  private(k)``, whose parts are ``parallel``, ``do``, and
``private`` with the argument ``k``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, list_children

# A line of an OpenMP directive, and what follows its sentinel:
# `` parallel`` of ``!$omp parallel``.
_OPENMP_DIRECTIVE = re.compile(r"(?i)\s*!\$omp\b(.*)")

# The start of a line that a compiler may read as more than a comment.
_SENTINEL = re.compile(r"\s*!\$")

# A token of a directive that runs no routine by itself: a literal constant,
# a name, an intrinsic operator, a parenthesis or a separator.
# A defined operator, ``.add.``, runs its function: it is no token.
_TOKEN = re.compile(
    r"""(?ix)\s*(
        '(?:[^']|'')*' | "(?:[^"]|"")*"
        | \.(?:true|false)\.(?:_\w+)?
        | \.(?:eq|ne|lt|le|gt|ge|and|or|not|eqv|neqv)\.
        | (?:\d+(?:\.(?![a-z]+\.)\d*)? | \.\d+)(?:[edq][+-]?\d+)?(?:_\w+)?
        | [a-z_]\w*
        | \*\* | // | == | /= | <= | >= | [-+*/<>(),:]
    )"""
)

# A name: ``num_threads`` of ``num_threads(4)``.
NAME = re.compile(r"(?i)[a-z_]\w*")

# The start of a THREADPRIVATE directive, its lines joined (see
# ``read_directive``).
_THREADPRIVATE = re.compile(r"(?i)\s*threadprivate\b")


class DirectivePart(NamedTuple):
    """
    A word of a directive's name, or a clause, with its arguments:
    ``DirectivePart("private", ("a", ",", "b"))`` for ``private(a, b)``.
    """

    # Lower case.
    word: str

    # The tokens between its parentheses, or None without parentheses.
    arguments: tuple[str, ...] | None


def read_directive(comment: Base) -> str | None:
    """
    Read the OpenMP directive that a comment opens, its lines joined as the
    compiler joins them, without its sentinels and comments.

    ``!$omp parallel &`` and ``!$omp& num_threads(nt())`` make
    `` parallel  num_threads(nt())``.
    Empty for another comment, and for a line that continues a directive.
    Returns None where the last line goes on.
    """
    opening = _OPENMP_DIRECTIVE.match(str(comment))
    if opening is None:
        return ""

    siblings = list_children(comment.parent)
    place = next(
        place for place, sibling in enumerate(siblings) if sibling is comment
    )
    before = _read_directive_line(reversed(siblings[:place]))
    if before is not None and before.endswith("&"):
        return ""

    text = _cut_comment(opening[1]).rstrip()
    after = iter(siblings[place + 1 :])
    while text.endswith("&"):
        line = _read_directive_line(after)
        if line is None:
            return None

        # A line that goes on with ``&`` goes on right after it.
        text = text.removesuffix("&") + (
            line.removeprefix("&") if line.startswith("&") else " " + line
        )
    return text


def _read_directive_line(siblings: Iterator[Base]) -> str | None:
    """
    Read the next line of an OpenMP directive among ``siblings``, past blank
    lines and other comments, without its sentinel and comment.

    Returns None where the next line that holds code is no such line.
    """
    for sibling in siblings:
        if kind_of(sibling) != "Comment":
            return None

        line = _OPENMP_DIRECTIVE.match(str(sibling))
        if line is not None:
            return _cut_comment(line[1]).strip()
        if _SENTINEL.match(str(sibling)):
            return None
    return None


def _cut_comment(line: str) -> str:
    """Cut what follows the ``!`` of a comment off a line of a directive."""
    quote = None
    for place, char in enumerate(line):
        if quote is not None:
            quote = None if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "!":
            return line[:place]
    return line


def list_tokens(text: str) -> list[str] | None:
    """
    List the tokens of ``_TOKEN`` that ``text`` holds.

    Returns None where it holds another.
    """
    tokens: list[str] = []
    place = 0
    end = len(text.rstrip())
    while place < end:
        token = _TOKEN.match(text, place)
        if token is None:
            return None
        tokens.append(token[1])
        place = token.end()
    return tokens


def split_directive(tokens: list[str]) -> list[DirectivePart] | None:
    """
    Split the tokens of a directive (see ``list_tokens``) into its parts:
    the words of its name and its clauses, each with its arguments.

    ``parallel do private(k), schedule(static)`` gives ``parallel``, ``do``,
    ``private`` and ``schedule``.
    ``enddo`` gives ``end`` and ``do``, as ``end do``.
    Returns None where a part is no name, or its parentheses do not match.
    """
    first = tokens[0].lower() if tokens else ""
    if first.startswith("end") and first != "end":
        tokens = ["end", first.removeprefix("end"), *tokens[1:]]

    parts: list[DirectivePart] = []
    place = 0
    while place < len(tokens):
        word = tokens[place]
        place += 1
        if word == "," and parts:
            continue
        if not NAME.fullmatch(word):
            return None

        if place == len(tokens) or tokens[place] != "(":
            parts.append(DirectivePart(word.lower(), None))
            continue

        depth = 0
        for end in range(place, len(tokens)):
            depth += {"(": 1, ")": -1}.get(tokens[end], 0)
            if depth == 0:
                parts.append(
                    DirectivePart(word.lower(), tuple(tokens[place + 1 : end]))
                )
                place = end + 1
                break
        else:
            return None
    return parts


def list_threadprivate_names(node: Base | None) -> set[str]:
    """
    List the lower-case names that the THREADPRIVATE directives among the
    comments of ``node`` name: ``{"mode"}`` for ``!$omp threadprivate(mode)``.

    The names of COMMON blocks, ``work`` of ``/work/``, are among them.
    """
    found: set[str] = set()
    for comment in walk(node):
        if kind_of(comment) != "Comment":
            continue

        directive = read_directive(comment)
        if directive and _THREADPRIVATE.match(directive):
            found.update(
                name.lower()
                for name in NAME.findall(_THREADPRIVATE.sub("", directive, 1))
            )
    return found
