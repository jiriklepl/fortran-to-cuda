"""Original lexical liveness context shared by preparation and emission."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.source_effects import Routine
from compiler.frontend.syntax import kind_of, list_children
from compiler.ir import CompilationError
from compiler.scopes.segments import SEQUENCE_CONSTRUCTS, Spans


@dataclass(frozen=True)
class OriginalRegionContext:
    """What stands around selected statements in their procedure."""

    # The statements and constructs that end before the selection starts.
    preceding: tuple[Base, ...]

    # Those that start after the selection ends.
    following: tuple[Base, ...]

    # What stands before the selection in a loop around it: the next iteration
    # of the loop runs it after the selection.
    # Also the DO WHILE statement of such a loop, which asks its condition
    # again.
    cyclic_following: tuple[Base, ...]


def collect_original_region_context(
    routine: Routine, sources: Sequence[Base], spans: Spans
) -> OriginalRegionContext:
    """
    Collect what stands around the selected statements in their procedure.

    Keeps excluded suffixes and backedges as distinct original paths.
    ``spans`` gives the source lines of the procedure's nodes, each worked
    out once while its tree does not change. Raises where nothing is
    selected, and where a selected node has no source lines.

    This function grants no definition or capture facts.
    """
    selected = [
        span for node in sources if (span := spans.find(node)) is not None
    ]
    if len(selected) < len(sources):
        raise CompilationError("source context has no prepared ordering span")

    if not selected:
        raise CompilationError(
            "original numerical context requires a nonempty selection"
        )

    first, last = (
        min(span[0] for span in selected),
        max(span[1] for span in selected),
    )
    before: list[Base] = []
    after: list[Base] = []
    cyclic: list[Base] = []

    def visit(node: Base) -> None:
        span = spans.find(node)
        if span is None:
            return

        low, high = span
        if high < first:
            before.append(node)
        elif low > last:
            after.append(node)
        elif kind_of(node) in SEQUENCE_CONSTRUCTS or (
            kind_of(node).endswith("_Construct") and hasattr(node, "content")
        ):
            # A construct that holds the selection: what stands in it before and
            # after the selection does too, in the branch of the selection and
            # in the others alike (such as the cases of a SELECT CASE).
            for child in node.content:
                visit(child)
            if kind_of(node) == "Block_Nonlabel_Do_Construct":

                def collect_cyclic(item: Base) -> None:
                    span = spans.find(item)
                    if span is None:
                        return

                    item_low, item_high = span
                    item_kind = kind_of(item)
                    if item_kind == "Comment":
                        return

                    if item_kind == "Nonlabel_Do_Stmt":
                        # A DO WHILE asks its condition again before every
                        # iteration; a counted DO reads its bounds once.
                        control = item.items[1]
                        if control is not None and control.items[0] is not None:
                            cyclic.append(item)
                        return

                    if item_high < first:
                        cyclic.append(item)
                    elif item_low <= last and hasattr(item, "content"):
                        for sub in item.content:
                            collect_cyclic(sub)

                for child in node.content:
                    collect_cyclic(child)

    for node in list_children(routine.execution):
        visit(node)
    return OriginalRegionContext(tuple(before), tuple(after), tuple(cyclic))
