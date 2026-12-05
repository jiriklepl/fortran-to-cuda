"""What a USE statement says: the module, and the names it brings into the scope."""

from __future__ import annotations

from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of

# The intrinsic modules of the IEEE procedures.
IEEE_MODULES = frozenset({"ieee_arithmetic", "ieee_exceptions"})


@dataclass(frozen=True)
class UseItem:
    """One name of the list of a USE statement: the name in the scope and the name in the module, in lower case.

    An operator or an assignment is named as it is written, such as ``operator(+)``.
    """

    local: str
    remote: str
    # Whether the statement gives the name in the scope with ``local => remote``.
    renamed: bool


@dataclass(frozen=True)
class UseStatement:
    """A USE statement."""

    # ``intrinsic`` or ``non_intrinsic`` where the statement says which module it means, else empty.
    nature: str
    module: str
    # Whether the list is an ONLY list: no other name of the module comes into the scope.
    only: bool
    items: tuple[UseItem, ...]


def _item(node: Base) -> UseItem:
    if kind_of(node) == "Rename":
        return UseItem(str(node.items[1]).lower(), str(node.items[2]).lower(), True)
    return UseItem(str(node).lower(), str(node).lower(), False)


def use_statement(node: Base) -> UseStatement:
    """What a ``Use_Stmt`` says."""
    nature, _, module, only, names = node.items
    return UseStatement("" if nature is None else str(nature).lower(), str(module).lower(),
                        str(only).upper().replace(" ", "") == ",ONLY:",
                        tuple(_item(name) for name in getattr(names, "items", ())))
