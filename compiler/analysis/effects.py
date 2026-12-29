"""
Scalar liveness and structural effects, independent of dependence mathematics.
"""

from __future__ import annotations

from collections.abc import Iterator

from compiler.analysis.affine import Affine, convert_to_model, name_value
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Block,
    If,
    Loop,
    Reference,
    Symbol,
    block_writes,
    list_referenced_symbols,
    statement_reads,
    walk_expr,
)
from compiler.ir.integers import evaluate_integer
from compiler.ir.nodes import walk_read_expressions, walk_statements


def collect_header_reads(loop: Loop) -> frozenset[Symbol]:
    """
    Collect the symbols that the header of the loop refers to.

    For `do i = 1, size(a, 1), k`: `a` and `k`.
    """
    return frozenset().union(
        *(
            list_referenced_symbols(expression)
            for expression in loop.list_header_expressions()
        )
    )


def collect_header_values(loop: Loop) -> frozenset[Symbol]:
    """
    Collect the variables whose values the header of the loop reads.

    An array of which the header takes an extent alone is not one of them.
    For `do i = m(1), size(a, 1)`: `m`.
    """
    return frozenset(
        node.symbol
        for expression in loop.list_header_expressions()
        for node in walk_expr(expression)
        if isinstance(node, (Reference, ArrayAccess))
    )


def has_iteration(loop: Loop) -> bool:
    """
    Tell whether the constant bounds and step of the loop give it an iteration.

    True for `do j = 1, 2` and `do j = 2, 1, -1`. False for `do j = 2, 1`, and
    for `do j = 1, n`, which may have none.
    """
    lower, upper, step = (
        evaluate_integer(expression)
        for expression in (loop.lower, loop.upper, loop.make_step_expression())
    )
    if lower is None or upper is None or step is None:
        return False
    return (step > 0 and lower <= upper) or (step < 0 and lower >= upper)


def walk_loops(block: Block) -> Iterator[Loop]:
    """Walk all loops of the block, those inside other statements included."""
    return (
        statement
        for statement in walk_statements(block)
        if isinstance(statement, Loop)
    )


def walk_assignments(block: Block) -> Iterator[Assignment]:
    """
    Walk all assignments of the block, those inside other statements included.
    """
    return (
        statement
        for statement in walk_statements(block)
        if isinstance(statement, Assignment)
    )


def depends_on_outer(loops: tuple[Loop, ...], axis: int) -> bool:
    """Does the trip count or first point depend on an outer iterator?"""
    return bool(
        collect_header_values(loops[axis])
        & {loop.iterator for loop in loops[:axis]}
    )


def can_count_rows(loops: tuple[Loop, ...]) -> bool:
    """Check that ISL can maximize the trip count over the enclosing loops."""
    for loop in loops:
        if not evaluate_integer(loop.make_step_expression()):
            return False
        environment = {
            symbol: Affine.make_variable(name_value(symbol))
            for symbol in collect_header_reads(loop)
        }
        if any(
            convert_to_model(bound, environment, {}) is None
            for bound in (loop.lower, loop.upper)
        ):
            return False
    return True


def split_mapped_prefix(loop: Loop) -> tuple[tuple[Loop, ...], Block]:
    """
    Split a nest into the loops to map and the body that they run.

    Offer perfectly nested loops whose headers read no value the body
    writes. An inner loop may count from an outer iterator, as in
    `do i = j, n` or `do i = 1+mod(j+k,2), n, 2`, when the bounds have
    an exact integer model and the steps are nonzero constants.
    """
    loops, body = [loop], loop.body
    written = block_writes(body)
    while len(body.statements) == 1 and isinstance(body.statements[0], Loop):
        inner = body.statements[0]
        outer = {item.iterator for item in loops}
        reads = collect_header_values(inner)
        if reads & (written - outer):
            break
        if reads & outer and not can_count_rows((*loops, inner)):
            break

        loops.append(inner)
        body = inner.body
    return tuple(loops), body


def collect_definite_writes(block: Block) -> frozenset[Symbol]:
    """
    Collect the scalars that the block defines on every control-flow path.

    A loop may run no iteration, so it defines its iterator alone.
    """
    defined: set[Symbol] = set()
    for statement in block.statements:
        if isinstance(statement, Assignment) and isinstance(
            statement.target, Reference
        ):
            defined.add(statement.target.symbol)
        elif isinstance(statement, If):
            defined.update(
                collect_definite_writes(statement.then_body)
                & collect_definite_writes(statement.else_body)
            )
        elif isinstance(statement, Loop):
            defined.add(statement.iterator)
    return frozenset(defined)


def collect_upward_reads(block: Block) -> frozenset[Symbol]:
    """
    Collect the symbols that the block reads before it defines them.

    They are what the block takes from the statements before it. Here they are
    `a`, `i` and `s`, not `t`:

        t = a(i)
        s = s + t
    """
    reads, defined = set[Symbol](), set[Symbol]()
    for statement in block.statements:
        if isinstance(statement, Assignment):
            reads.update(statement_reads(statement) - defined)
            if isinstance(statement.target, Reference):
                defined.add(statement.target.symbol)
        elif isinstance(statement, If):
            incoming = (
                list_referenced_symbols(statement.condition)
                | collect_upward_reads(statement.then_body)
                | collect_upward_reads(statement.else_body)
            )
            reads.update(incoming - defined)
            defined.update(
                collect_definite_writes(statement.then_body)
                & collect_definite_writes(statement.else_body)
            )
        else:
            incoming = collect_header_reads(statement) | (
                collect_upward_reads(statement.body) - {statement.iterator}
            )
            reads.update(incoming - defined)
            defined.add(statement.iterator)
    return frozenset(reads)


def collect_array_effects(
    block: Block,
) -> tuple[tuple[Symbol, ...], tuple[Symbol, ...]]:
    """
    Collect the arrays whose elements the block reads, and those it writes.

    Both are in the order of the arrays' ids. An array of which the block takes
    an extent alone, with SIZE, is not read. An array that only one branch of
    an IF writes is written.
    """
    reads = {
        node.symbol
        for expression in walk_read_expressions(block)
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    }
    writes = {
        statement.target.symbol
        for statement in walk_assignments(block)
        if isinstance(statement.target, ArrayAccess)
    }
    return tuple(sorted(reads, key=lambda s: s.id)), tuple(
        sorted(writes, key=lambda s: s.id)
    )
