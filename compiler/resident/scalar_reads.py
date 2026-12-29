"""
Where a **Routine** reads the scalars that its **Nests** set.

A rewritten **Nest** computes ``p`` in copies of its own, so the routine's
``p`` keeps an old value:

    do i = 1, size(x)
      p = abs(x(i))
      s = max(s, p)
    end do
    y(1) = p

``ScalarReads`` finds the statement ``y(1) = p`` that needs the new one.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from functools import cached_property

from fparser.two.utils import Base

from compiler.frontend.control_flow import ControlFlow, Effects, FirstRead
from compiler.frontend.syntax import (
    find_do_counter,
    get_assignment_target,
    kind_of,
    list_children,
    require_part,
    walk_variable_names,
)
from compiler.resident.names import Names


class ScalarReads:
    """
    The reads of a **Routine**'s scalars, along every way control can take.

    The tree must not change while the answers are in use.
    """

    def __init__(self, names: Names) -> None:
        self._names = names

    @cached_property
    def _flow(self) -> ControlFlow:
        execution = require_part(self._names.node, "Execution_Part")
        return ControlFlow(list_children(execution))

    def find_later(
        self, nest: Base, scalars: Collection[str]
    ) -> dict[str, FirstRead]:
        """
        Find the ``scalars`` whose value from ``nest`` a later statement may
        read (see ``ControlFlow.find_later_reads``).
        """
        return self._flow.find_later_reads([nest], scalars, _describe)

    def find_carried(
        self, body: Sequence[Base], scalars: Collection[str]
    ) -> dict[str, FirstRead]:
        """
        Find the ``scalars`` whose value one iteration of a loop with this
        ``body`` may read from an earlier one.
        """
        return ControlFlow(body).find_first_reads(scalars, _describe)


def _describe(part: Base) -> Effects[str]:
    """Describe what a part of the flow does with the routine's scalars."""
    written = None
    if kind_of(part) == "Assignment_Stmt":
        target = get_assignment_target(part)
        written = target if kind_of(target) == "Name" else None
    elif (
        kind_of(part) == "Loop_Control"
        and (counter := find_do_counter(part)) is not None
    ):
        written = counter.variable

    return Effects(
        reads={
            str(name).lower()
            for name in walk_variable_names(part)
            if name is not written
        },
        sets=() if written is None else {str(written).lower()},
    )
