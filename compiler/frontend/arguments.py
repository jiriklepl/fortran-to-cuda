"""
The actual arguments of a reference, each with the dummy argument it is for.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum, auto

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of


class Misplaced(Enum):
    """How an actual argument fails to be for one dummy argument."""

    UNKNOWN_KEYWORD = auto()
    POSITIONAL_AFTER_KEYWORD = auto()
    TOO_MANY = auto()
    DUPLICATE = auto()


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


def read_keyword(actual: Base) -> str | None:
    """
    Read the keyword of an actual argument as it is written.

    In ``scale(a, N=3)`` it is ``N`` for ``N=3``, and None for ``a``, which is
    positional.
    """
    # fparser reads ``f(N=3)`` as a structure constructor where it does not
    # know ``f``.
    return (
        str(actual.items[0])
        if kind_of(actual) in {"Actual_Arg_Spec", "Component_Spec"}
        else None
    )


def find_sole_actual(argument_list: Base | None, keyword: str) -> Base | None:
    """
    Find the actual argument of a reference that has exactly one.

    It may be given by position or by ``keyword``, which is in lower case: for
    the keyword ``x`` it is ``1.0d0`` in both ``kind(1.0d0)`` and
    ``kind(X=1.0d0)``. Returns None where the reference has no argument, more
    than one, or one with another keyword.
    """
    actuals = getattr(argument_list, "items", ())
    if len(actuals) != 1:
        return None

    written = read_keyword(actuals[0])
    if written is None:
        return actuals[0]
    return actuals[0].items[1] if written.lower() == keyword else None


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
    keyword_seen = False
    for position, actual in enumerate(actuals):
        keyword = read_keyword(actual)
        if keyword is not None:
            keyword_seen = True
            dummy, value = keyword.lower(), actual.items[1]
            if dummy not in dummies:
                raise MisplacedArgument(Misplaced.UNKNOWN_KEYWORD, keyword)
        else:
            if keyword_seen:
                raise MisplacedArgument(Misplaced.POSITIONAL_AFTER_KEYWORD)

            if position >= len(dummies):
                raise MisplacedArgument(Misplaced.TOO_MANY)

            dummy, value = dummies[position], actual

        if dummy in values:
            raise MisplacedArgument(Misplaced.DUPLICATE, dummy)

        values[dummy] = value
    return values
