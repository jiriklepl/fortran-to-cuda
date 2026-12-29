"""Deterministic locality schedules for already-proved parallel regions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

from compiler.analysis.dependence import Affine, convert_to_affine, name_value
from compiler.analysis.effects import depends_on_outer
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    If,
    Loop,
    ParallelRegion,
    Reference,
    RegionSchedule,
    list_referenced_symbols,
    walk_expr,
)
from compiler.ir.integers import (
    LinearTerms,
    collect_linear_terms,
    evaluate_integer,
)
from compiler.ir.nodes import list_read_expressions, walk_statements

if TYPE_CHECKING:
    from collections.abc import Mapping

    from compiler.driver.options import CompilerOptions
    from compiler.ir import Block, ExecutionPlan, Expr, Symbol


def _find_coefficient(expression: Expr, iterator: Symbol) -> int | None:
    """
    Find the coefficient of the iterator in a subscript.

    For ``i`` in ``2 * i + j``: 2. For ``k``: 0.

    Returns None where the coefficient is not known, which withholds credit for
    the access.
    """

    def collect_leaf(node: Expr) -> LinearTerms[Symbol] | None:
        if isinstance(node, Reference):
            return LinearTerms({node.symbol: 1}, 0)
        if iterator not in list_referenced_symbols(node):
            return LinearTerms({}, 0)

        if isinstance(node, Binary):
            if node.operator == "*":
                for scalar, value in (
                    (node.left, node.right),
                    (node.right, node.left),
                ):
                    factor = evaluate_integer(scalar)
                    if factor is not None:
                        return scale(value, factor)
            if node.operator == "/":
                divisor = evaluate_integer(node.right)
                if divisor in {-1, 1}:
                    return scale(node.left, divisor)
        return None

    def scale(node: Expr, factor: int) -> LinearTerms[Symbol] | None:
        coefficient = _find_coefficient(node, iterator)
        return (
            None
            if coefficient is None
            else LinearTerms({iterator: coefficient * factor}, 0)
        )

    # Factors and divisors must be constant before cancellation.
    # In i * (j - j), the coefficient of i stays unknown.
    value = collect_linear_terms(
        expression, collect_leaf, frozenset({"+", "-"})
    )
    return None if value is None else value.terms.get(iterator, 0)


def _walk_weighted_accesses(block: Block) -> Iterator[tuple[ArrayAccess, int]]:
    """
    Walk every array access of the block, each with its weight.

    A written element counts twice, a read one once.
    """
    for statement in walk_statements(block):
        if isinstance(statement, Assignment) and isinstance(
            statement.target, ArrayAccess
        ):
            yield statement.target, 2
        yield from (
            (node, 1)
            for expression in list_read_expressions(statement)
            for node in walk_expr(expression)
            if isinstance(node, ArrayAccess)
        )


def _compute_axis_scores(region: ParallelRegion) -> tuple[tuple[int, ...], ...]:
    """
    Score how the loops of the region walk the dimensions of the arrays.

    The result has, for each loop, one score for each dimension. The score adds
    up the weights of the accesses in which the loop's iterator moves the
    subscript of that dimension alone, by one element an iteration. A loop
    of stride other than 1 or -1 scores only for a varying row, so the
    contiguous subscript of a parity sweep still runs fastest.
    """
    accesses = tuple(_walk_weighted_accesses(region.body))
    rank = max((access.symbol.rank for access, _ in accesses), default=0)
    scores: list[tuple[int, ...]] = []
    for axis, loop in enumerate(region.loops):
        score = [0] * rank
        stride = evaluate_integer(loop.make_step_expression())
        if stride in {-1, 1} or depends_on_outer(region.loops, axis):
            for access, weight in accesses:
                coefficients = tuple(
                    _find_coefficient(index, loop.iterator)
                    for index in access.indices
                )
                varying = [
                    index
                    for index, coefficient in enumerate(coefficients)
                    if coefficient != 0
                ]
                if len(varying) == 1 and coefficients[varying[0]] in {-1, 1}:
                    score[varying[0]] += weight
        scores.append(tuple(score))
    return tuple(scores)


# How far a compact stencil reaches along a loop, at most: the four elements
# between the ends of a fourth-order difference.
# What an iteration shares with its neighbours along such a loop is at hand in
# whatever order the loops run; ELMM's kernels of that kind ran 2% slower with
# that loop moved up (RTX 3060 Ti, planes of 256x256).
_COMPACT_REACH = 4


class _Span(NamedTuple):
    """
    A subscript as the loops and the values of the start give it: what it adds
    up, but for a whole number that lies between two bounds.
    """

    # What the subscript adds up: names of affine variables with their
    # coefficients.
    terms: tuple[tuple[str, int], ...]

    # The bounds of the whole number.
    lowest: int
    highest: int


class _Walk(NamedTuple):
    """
    How subscripts of one dimension of one array follow one loop.

    The subscripts that share it differ by whole numbers alone.
    """

    symbol: Symbol
    dimension: int

    # The name that stands for the loop in the subscript, such as ``a0`` for the
    # outermost loop of the region.
    axis: str

    # 1 or -1.
    coefficient: int

    # The other terms of the subscript.
    rest: tuple[tuple[str, int], ...]


def _compute_reaches(region: ParallelRegion) -> tuple[int, ...]:
    """
    Compute how far along each loop one iteration reaches into an array.

    A reach is how far apart, at most, the elements of one array lie that one
    iteration uses.

    ``u(i, j, k-3)`` and ``u(i, j, k+3)`` are six apart along the loop over
    ``k``, and so are the elements that a loop inside the iteration reads from
    ``k-3`` to ``k+3``. An iteration uses again what the iterations before it
    along such a loop brought in, if those ran shortly before.
    """
    axes = {loop.iterator: f"a{axis}" for axis, loop in enumerate(region.loops)}
    found: dict[_Walk, list[int]] = {}

    def find_span(
        expression: Expr, inner: Mapping[Symbol, _Span]
    ) -> _Span | None:
        symbols = list_referenced_symbols(expression)
        form = convert_to_affine(
            expression,
            {
                symbol: Affine.make_variable(name_value(symbol))
                for symbol in symbols
            },
            {
                symbol: Affine.make_variable(axes.get(symbol, f"s{symbol.id}"))
                for symbol in symbols
                if symbol in axes or symbol in inner
            },
        )
        if form is None:
            return None

        value = Affine(0, form.terms)
        lowest = highest = form.constant
        for symbol, counted in inner.items():
            coefficient = dict(form.terms).get(f"s{symbol.id}", 0)
            if coefficient not in {-1, 0, 1}:
                return None

            if coefficient:
                value = value.add(
                    Affine(0, ((f"s{symbol.id}", -coefficient),))
                ).add(Affine(0, counted.terms).scale(coefficient))
                lowest += (
                    counted.lowest if coefficient > 0 else -counted.highest
                )
                highest += (
                    counted.highest if coefficient > 0 else -counted.lowest
                )
        return _Span(value.terms, lowest, highest)

    def note_reaches(expression: Expr, inner: Mapping[Symbol, _Span]) -> None:
        for node in walk_expr(expression):
            if not isinstance(node, ArrayAccess):
                continue

            for dimension, index in enumerate(node.indices):
                value = find_span(index, inner)
                for name, coefficient in (
                    value.terms if value is not None else ()
                ):
                    if name in axes.values() and coefficient in {-1, 1}:
                        assert value is not None
                        rest = tuple(
                            term for term in value.terms if term[0] != name
                        )
                        ends = found.setdefault(
                            _Walk(
                                node.symbol, dimension, name, coefficient, rest
                            ),
                            [value.lowest, value.highest],
                        )
                        ends[0], ends[1] = (
                            min(ends[0], value.lowest),
                            max(ends[1], value.highest),
                        )

    def visit(block: Block, inner: Mapping[Symbol, _Span]) -> None:
        for statement in block.statements:
            if isinstance(statement, Assignment):
                note_reaches(statement.target, inner)
                note_reaches(statement.value, inner)
            elif isinstance(statement, If):
                note_reaches(statement.condition, inner)
                visit(statement.then_body, inner)
                visit(statement.else_body, inner)
            elif isinstance(statement, Loop):
                for expression in statement.list_header_expressions():
                    note_reaches(expression, inner)
                first, last = (
                    find_span(statement.lower, inner),
                    find_span(statement.upper, inner),
                )
                counted = dict(inner)
                counted.pop(statement.iterator, None)

                # A loop inside the iteration that counts by one between bounds
                # that differ by a number.
                if (
                    first is not None
                    and last is not None
                    and first.terms == last.terms
                    and evaluate_integer(statement.make_step_expression()) == 1
                ):
                    counted[statement.iterator] = _Span(
                        first.terms, first.lowest, last.highest
                    )

                visit(statement.body, counted)

    visit(region.body, {})
    return tuple(
        max(
            (
                ends[1] - ends[0]
                for walk, ends in found.items()
                if walk.axis == name
            ),
            default=0,
        )
        for name in axes.values()
    )


def schedule_plan(
    plan: ExecutionPlan, *, options: CompilerOptions
) -> ExecutionPlan:
    """
    Attach schedules without changing source loops or their bound evaluation
    order.

    The loop that walks the arrays along their first dimension runs fastest,
    so that threads next to each other use elements next to each other. The
    others keep the order of the dimensions they walk, unless an iteration
    reaches further along one of them than a compact stencil does: that loop
    comes first of them, the furthest-reaching before the others. What an
    iteration shares with its neighbours along such a loop is many planes of
    the arrays in the order of the dimensions, more than stay at hand, and a
    few lines in this one.
    """

    def schedule_region(
        region: ParallelRegion,
    ) -> tuple[ParallelRegion, tuple[str]]:
        scores = _compute_axis_scores(region)
        reaches = _compute_reaches(region)
        axes = tuple(reversed(range(len(region.loops))))
        if options.resolved_schedule == "auto":
            axes = tuple(
                sorted(
                    axes, key=lambda axis: (scores[axis], axis), reverse=True
                )
            )
            axes = (
                *axes[:1],
                *sorted(
                    axes[1:],
                    key=lambda axis: max(reaches[axis], _COMPACT_REACH),
                    reverse=True,
                ),
            )
        order = ",".join(region.loops[axis].iterator.name for axis in axes)
        report = (
            f"region {region.id}: {options.resolved_schedule} schedule fastest-first [{order}], "
            f"locality scores={scores}, reaches={reaches}, tiles=none"
        )
        return replace(region, schedule=RegionSchedule(axes)), (report,)

    return plan.map_regions(schedule_region)
