"""
The actual arguments of a reference, each with the dummy argument it is for.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from enum import Enum, auto
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    get_actual_value,
    get_keyword,
    list_children,
)


class Misplaced(Enum):
    """How an actual argument fails to be for one dummy argument."""

    UNKNOWN_KEYWORD = auto()
    POSITIONAL_AFTER_KEYWORD = auto()
    TOO_MANY = auto()
    DUPLICATE = auto()


_MISPLACED = {
    Misplaced.UNKNOWN_KEYWORD: "unknown keyword {name}",
    Misplaced.POSITIONAL_AFTER_KEYWORD: "positional argument after keyword",
    Misplaced.TOO_MANY: "too many arguments",
    Misplaced.DUPLICATE: "duplicate argument {name}",
}


class MisplacedArgument(Exception):
    """
    The first actual argument of a reference that is for no dummy argument, or
    for one that has an argument.

    ``name`` is the keyword as it is written for an unknown keyword, and the
    dummy argument for a duplicate.
    """

    def __init__(self, reason: Misplaced, name: str = ""):
        super().__init__(reason.name)
        self.reason, self.name = reason, name

    def describe(self, callee: str, *, intrinsic: bool = False) -> str:
        """Name the call and its first misplaced argument."""
        problem = _MISPLACED[self.reason].format(name=self.name)
        target = f"intrinsic {callee.upper()}" if intrinsic else callee
        return f"{problem} in call to {target}"


def find_sole_actual(argument_list: Base | None, keyword: str) -> Base | None:
    """
    Find the actual argument of a reference that has exactly one.

    It may be given by position or by ``keyword``, which is in lower case: for
    the keyword ``x`` it is ``1.0d0`` in both ``kind(1.0d0)`` and
    ``kind(X=1.0d0)``. Returns None where the reference has no argument, more
    than one, or one with another keyword.
    """
    actuals = list_children(argument_list)
    if len(actuals) != 1:
        return None

    written = get_keyword(actuals[0])
    if written is not None and written.lower() != keyword:
        return None
    return get_actual_value(actuals[0])


class Actual[Dummy](NamedTuple):
    """Value without its keyword and the dummy it supplies, if known."""

    value: Base
    dummy: Dummy | None


def list_explicit_dummies(
    dummies: Iterable[str], passed: str | None
) -> list[str]:
    """Omit the passed object wherever PASS places it in the header."""
    return [name for name in dummies if name != passed]


def pair_actuals(
    dummies: Sequence[str],
    actuals: Iterable[Base],
    first: int = 0,
    *,
    strict: bool = False,
) -> Iterator[Actual[str]]:
    """
    Pair each actual argument with its dummy, in written order.

    ``first`` skips dummies already supplied, such as the object in a
    type-bound call. A misplaced argument gets None unless ``strict``
    asks to raise at the first one.
    """
    available = dummies[first:]
    seen: set[str] = set()
    keyword_seen = False
    for position, actual in enumerate(actuals):
        keyword = get_keyword(actual)
        dummy = None
        problem = None
        if keyword is not None:
            keyword_seen = True
            dummy = keyword.lower()
            if dummy not in available:
                problem = Misplaced.UNKNOWN_KEYWORD
        elif keyword_seen:
            problem = Misplaced.POSITIONAL_AFTER_KEYWORD
        elif position >= len(available):
            problem = Misplaced.TOO_MANY
        else:
            dummy = available[position]

        if dummy is not None and dummy in seen:
            problem = Misplaced.DUPLICATE
        if problem is not None and strict:
            name = keyword if problem is Misplaced.UNKNOWN_KEYWORD else dummy
            raise MisplacedArgument(problem, name or "")

        if problem is not None:
            dummy = None
        elif dummy is not None:
            seen.add(dummy)
        yield Actual(get_actual_value(actual), dummy)


def match_actuals_to_dummies(
    dummies: Sequence[str], actuals: Sequence[Base]
) -> dict[str, Base]:
    """
    Match the actual arguments of a reference to the dummy arguments.

    Returns the actual argument of each dummy argument, in the order the
    actual arguments are written. For the dummy arguments ``arr``, ``val``
    and ``n``, the arguments of ``scale(a, n=3)`` give
    ``{"arr": a, "n": 3}``.

    Positional arguments are for the dummy arguments in their order and
    precede those with keywords. A dummy argument without an actual argument
    has no entry. The first argument that is not in its place raises
    ``MisplacedArgument``.
    """
    values: dict[str, Base] = {}
    for value, dummy in pair_actuals(dummies, actuals, strict=True):
        assert dummy is not None
        values[dummy] = value
    return values


def map_actual_arguments(
    dummies: Sequence[str], actuals: Sequence[Base]
) -> dict[str, Base] | None:
    """Match actual arguments, returning None for any misplaced argument."""
    try:
        return match_actuals_to_dummies(dummies, actuals)
    except MisplacedArgument:
        return None
