"""Attach checked addressing decisions without modifying source expressions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from operator import attrgetter
from typing import TYPE_CHECKING

from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    Expr,
    If,
    IntrinsicCall,
    ParallelRegion,
    Reference,
    RegionAddressing,
    SubscriptDecision,
    Symbol,
    Unary,
    walk_expr,
)
from compiler.ir.nodes import format_expr, walk_statements

from .ranges import bound_iterator_range, prove_range

if TYPE_CHECKING:
    from compiler.driver.options import CompilerOptions
    from compiler.ir import ExecutionPlan

# How the reports write a symbol: by its name in the source.
_SOURCE_NAME = attrgetter("name")


def _list_body_subscripts(block: Block) -> Iterator[Expr]:
    """
    List the subscripts of the block's array accesses in source order.

    They are those of targets, values and conditions. Sequential loop headers
    keep their source lowering, accesses included, and give none.

    For `a(i + 1, j) = b(i, j)`: `i + 1`, `j`, `i` and `j`.
    """
    for statement in walk_statements(block):
        if isinstance(statement, Assignment):
            expressions: tuple[Expr, ...] = (statement.target, statement.value)
        else:
            expressions = (
                (statement.condition,) if isinstance(statement, If) else ()
            )
        for expression in expressions:
            for node in walk_expr(expression):
                if isinstance(node, ArrayAccess):
                    yield from node.indices


def _collect_mapped_references(
    expression: Expr, mapped: set[Symbol]
) -> set[Symbol]:
    """
    Collect the symbols of `mapped` that the arithmetic of a subscript reads.

    `mapped` holds the iterators of the region's loops. For `i + m(j)` with
    `i` and `j` mapped: `i` alone.
    """
    if isinstance(expression, Reference):
        return {expression.symbol} & mapped
    if isinstance(expression, Unary):
        return _collect_mapped_references(expression.operand, mapped)
    if isinstance(expression, Binary):
        return _collect_mapped_references(
            expression.left, mapped
        ) | _collect_mapped_references(expression.right, mapped)
    if isinstance(expression, IntrinsicCall):
        return set[Symbol]().union(
            *(
                _collect_mapped_references(argument, mapped)
                for argument in expression.arguments
            )
        )

    # An array load is one source-width value.
    # Its subscripts are separate sites.
    return set()


def _plan_region_addressing(
    region: ParallelRegion, *, enabled: bool
) -> RegionAddressing:
    """
    Decide for each subscript of the region whether it is computed wide.

    A subscript is wide when the range of its arithmetic is proved and it reads
    an iterator of the region's loops. With `enabled` false every subscript
    keeps the INTEGER arithmetic of the source.
    """
    ranges = tuple(
        (loop.iterator, bound_iterator_range(loop)) for loop in region.loops
    )
    environment = dict(ranges)
    mapped = set(environment)
    body = region.body

    # Facts are uniform across a region: only mapped iterators are refined.
    # Equal expressions can share decisions without conflating scalar lifetimes.
    occurrences = Counter(_list_body_subscripts(body))

    decisions: list[SubscriptDecision] = []
    wide_iterators: set[Symbol] = set()
    for expression, count in occurrences.items():
        proof = prove_range(expression, environment)
        references = _collect_mapped_references(expression, mapped)
        mode = "source"
        reason = proof.reason
        if not enabled:
            reason = "source indexing requested"
        elif not references:
            reason = "no mapped iterator in subscript arithmetic"
        elif proof.interval is not None:
            mode = "wide"
            wide_iterators.update(references)
        decisions.append(
            SubscriptDecision(expression, mode, proof.interval, reason, count)
        )

    return RegionAddressing(
        tuple(decisions),
        ranges,
        tuple(
            loop.iterator
            for loop in region.loops
            if loop.iterator in wide_iterators
        ),
    )


def plan_addressing(
    plan: ExecutionPlan, *, options: CompilerOptions
) -> ExecutionPlan:
    """Select wide-safe subscripts after scheduling, retaining all source IR."""

    def address_region(
        region: ParallelRegion,
    ) -> tuple[ParallelRegion, list[str]]:
        addressing = _plan_region_addressing(
            region, enabled=options.resolved_indexing == "auto"
        )
        total = sum(decision.occurrences for decision in addressing.decisions)
        wide = sum(
            decision.occurrences
            for decision in addressing.decisions
            if decision.mode == "wide"
        )
        reports = [
            f"region {region.id}: {options.resolved_indexing} indexing, {wide}/{total} subscripts widened"
        ]
        for decision in addressing.decisions:
            interval = decision.interval
            bounds = (
                f" [{interval.lower}, {interval.upper}]"
                if interval is not None
                else ""
            )
            reports.append(
                f"  {format_expr(decision.expression, _SOURCE_NAME)}: {decision.mode}{bounds}; {decision.reason} "
                f"({decision.occurrences} occurrence(s))"
            )
        return replace(region, addressing=addressing), reports

    return plan.map_regions(address_region)
