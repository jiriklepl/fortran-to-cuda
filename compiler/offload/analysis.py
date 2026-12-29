"""
Physical footprints of the regions of an already-proved plan.

This module never uses dependence-report coordinates as memory addresses: the
dependence proof may replace nonlinear subscripts with injective surrogates.
Unknown physical accesses select whole-array transfers, not a legality failure.

Boxes have inclusive *logical* indices: the elements that the region's loops
reach. Emitters must check that those loops have iterations before evaluating a
box, preserve elements in every downloaded write box, and check arithmetic and
actual array bounds before using a section. Conditional stores give
conservative boxes: uploading the write boxes preserves holes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple

from compiler.analysis.dependence import (
    Affine,
    convert_to_affine,
    name_size,
    name_value,
)
from compiler.analysis.effects import depends_on_outer
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    Expr,
    If,
    IntrinsicCall,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    ScalarType,
    Size,
    Statement,
    Symbol,
    Unary,
    block_writes,
    list_referenced_symbols,
    substitute_reads,
    walk_expr,
)
from compiler.ir.integers import evaluate_integer, make_integer
from compiler.ir.nodes import list_read_expressions, walk_statements


@dataclass(frozen=True)
class Box:
    """A rectangular section of an array."""

    # The first and the last index along each dimension, both inclusive.
    lower: tuple[Expr, ...]
    upper: tuple[Expr, ...]


@dataclass(frozen=True)
class Footprint:
    """What a region reads and writes of one array."""

    symbol: Symbol

    # The boxes of the array that the region reads, and those that it writes.
    reads: tuple[Box, ...] = ()
    writes: tuple[Box, ...] = ()

    # True where a read, or a write, has no box: it may reach any element.
    full_read: bool = False
    full_write: bool = False

    # False where an access has no box or is conditional: the boxes are then
    # conservative.
    exact: bool = True


@dataclass(frozen=True)
class Unit:
    """A region with the footprints of its arrays."""

    region: ParallelRegion

    # One footprint for each array of the region, in the order of the arrays'
    # ids.
    footprints: tuple[Footprint, ...]


def _find_constant(expression: Expr) -> int | None:
    """Find the value of a constant INTEGER expression; None for any other."""
    try:
        return evaluate_integer(expression)
    except CompilationError:
        return None


def _add(left: Expr, right: Expr) -> Expr:
    a, b = _find_constant(left), _find_constant(right)
    if a is not None and b is not None:
        return make_integer(a + b)
    if a == 0:
        return right
    if b == 0:
        return left
    return Binary("+", left, right)


def _scale(expression: Expr, value: int) -> Expr:
    constant = _find_constant(expression)
    if constant is not None:
        return make_integer(constant * value)
    if value == 0:
        return make_integer(0)
    if value == 1:
        return expression
    if value == -1:
        return Unary("-", expression)
    return Binary("*", make_integer(value), expression)


def _is_safe_query(expression: Expr, invariants: frozenset[Symbol]) -> bool:
    """
    Tell whether the expression can be evaluated before the region runs.

    Its arithmetic must be total after the descriptor guards; the emitter checks
    the numeric range. Division requires a positive INTEGER constant
    denominator. Array accesses, local scalar state, and model inquiries with
    unevaluated operands are not hoisted. `invariants` holds the symbols whose
    values the host holds when the region starts and the region keeps.
    """
    if isinstance(expression, Literal):
        return (
            expression.dtype is ScalarType.INTEGER
            and _find_constant(expression) is not None
        )
    if isinstance(expression, Reference):
        symbol = expression.symbol
        return (
            symbol in invariants
            and not symbol.rank
            and symbol.dtype is ScalarType.INTEGER
        )
    if isinstance(expression, Size):
        return (
            expression.symbol in invariants
            and 1 <= expression.dimension <= expression.symbol.rank
        )
    if isinstance(expression, Unary):
        return expression.operator in {"+", "-"} and _is_safe_query(
            expression.operand, invariants
        )
    if isinstance(expression, Binary):
        if expression.operator == "/":
            denominator = _find_constant(expression.right)
            return (
                denominator is not None
                and denominator > 0
                and _is_safe_query(expression.left, invariants)
            )
        return expression.operator in {"+", "-", "*"} and all(
            _is_safe_query(value, invariants)
            for value in (expression.left, expression.right)
        )
    return (
        isinstance(expression, IntrinsicCall)
        and expression.name.lower() in {"min", "max"}
        and expression.dtype is ScalarType.INTEGER
        and all(
            _is_safe_query(value, invariants) for value in expression.arguments
        )
    )


def _canonicalize(expression: Expr, invariants: frozenset[Symbol]) -> Expr:
    """
    Write an invariant offset in one form, so that equal offsets compare equal.

    Both `n + 2 - 1` and `1 + n` become `1 + n`.

    It reuses the compiler's affine arithmetic. An expression that is not
    affine is returned as it is.
    """
    environment = {
        symbol: Affine.make_variable(name_value(symbol))
        for symbol in invariants
        if not symbol.rank and symbol.dtype is ScalarType.INTEGER
    }
    atoms: dict[str, Expr] = {
        name_value(symbol): Reference(symbol) for symbol in environment
    }
    for symbol in invariants:
        for dimension in range(1, symbol.rank + 1):
            atoms[name_size(symbol, dimension)] = Size(symbol, dimension)
    value = convert_to_affine(expression, environment, {})
    if value is None:
        return expression

    result: Expr = make_integer(value.constant)
    for name, coefficient in value.terms:
        result = _add(result, _scale(atoms[name], coefficient))
    return result


class _IndexTerms(NamedTuple):
    """
    A subscript as a sum of loop variables with integer coefficients and an
    offset that no loop changes.
    """

    # The coefficient of each loop variable, by the number of its loop.
    coefficients: dict[int, int]
    offset: Expr


def _find_index_terms(
    expression: Expr,
    iterators: Mapping[Symbol, int],
    invariants: frozenset[Symbol],
) -> _IndexTerms | None:
    """
    Find the loop coefficients and the invariant offset of a subscript.

    For `2 * i + n`, where `i` is the iterator of loop 0: the coefficient 2 for
    loop 0, and the offset `n`.

    `iterators` gives the number of each loop by its iterator. Returns None for
    a subscript that is no such sum.
    """
    if _is_safe_query(expression, invariants):
        return _IndexTerms({}, _canonicalize(expression, invariants))
    if isinstance(expression, Reference) and expression.symbol in iterators:
        return _IndexTerms({iterators[expression.symbol]: 1}, make_integer(0))
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        value = _find_index_terms(expression.operand, iterators, invariants)
        if value is not None:
            sign = -1 if expression.operator == "-" else 1
            return _IndexTerms(
                {
                    axis: sign * coefficient
                    for axis, coefficient in value.coefficients.items()
                },
                _scale(value.offset, sign),
            )
    if isinstance(expression, Binary) and expression.operator in {
        "+",
        "-",
        "*",
    }:
        left = _find_index_terms(expression.left, iterators, invariants)
        right = _find_index_terms(expression.right, iterators, invariants)
        if left is None or right is None:
            return None
        if expression.operator == "*":
            for scalar, value in (
                (expression.left, right),
                (expression.right, left),
            ):
                factor = _find_constant(scalar)
                if factor is not None:
                    return _IndexTerms(
                        {
                            axis: factor * coefficient
                            for axis, coefficient in value.coefficients.items()
                            if factor * coefficient
                        },
                        _scale(value.offset, factor),
                    )
            return None

        sign = -1 if expression.operator == "-" else 1
        coefficients = dict(left.coefficients)
        for axis, coefficient in right.coefficients.items():
            coefficients[axis] = coefficients.get(axis, 0) + sign * coefficient
        return _IndexTerms(
            {
                axis: coefficient
                for axis, coefficient in coefficients.items()
                if coefficient
            },
            _canonicalize(
                _add(left.offset, _scale(right.offset, sign)), invariants
            ),
        )
    return None


def _find_access_box(
    access: ArrayAccess, loops: Sequence[Loop], invariants: frozenset[Symbol]
) -> Box | None:
    """
    Find the box of the elements that the access reaches over the loops.

    For `a(i + 1, n)` in `do i = 1, m`: from `(2, n)` to `(1 + m, n)`.

    Returns None unless each subscript is invariant, or is an invariant offset
    plus or minus the iterator of a loop. That loop must have the stride 1 or
    -1, bounds that can be evaluated before the region runs, and its iterator
    in no other subscript.
    """
    iterators = {loop.iterator: axis for axis, loop in enumerate(loops)}
    lower, upper, used_axes = list[Expr](), list[Expr](), set[int]()
    for expression in access.indices:
        value = _find_index_terms(expression, iterators, invariants)
        if value is None or len(value.coefficients) > 1:
            return None

        coefficients, offset = value
        if not coefficients:
            lo = hi = offset
        else:
            ((axis, coefficient),) = coefficients.items()
            if abs(coefficient) != 1 or axis in used_axes:
                return None

            used_axes.add(axis)
            loop = loops[axis]
            stride = _find_constant(loop.make_step_expression())
            if stride not in {-1, 1}:
                return None

            first, last = (
                (loop.lower, loop.upper)
                if stride == 1
                else (loop.upper, loop.lower)
            )
            if not (
                _is_safe_query(first, invariants)
                and _is_safe_query(last, invariants)
            ):
                return None

            lo, hi = (first, last) if coefficient == 1 else (last, first)
            lo = _canonicalize(
                _add(_scale(lo, coefficient), offset), invariants
            )
            hi = _canonicalize(
                _add(_scale(hi, coefficient), offset), invariants
            )
            if not (
                _is_safe_query(lo, invariants)
                and _is_safe_query(hi, invariants)
            ):
                return None
        lower.append(lo)
        upper.append(hi)
    return Box(tuple(lower), tuple(upper))


def _merge_footprints(footprints: Iterable[Footprint]) -> tuple[Footprint, ...]:
    """
    Merge the footprints into one for each array.

    They come in the order of the arrays' ids. Boxes of the same bounds become
    one.
    """
    by_symbol: dict[Symbol, list[Footprint]] = {}
    for footprint in footprints:
        by_symbol.setdefault(footprint.symbol, []).append(footprint)
    return tuple(
        Footprint(
            symbol,
            tuple(
                dict.fromkeys(box for value in values for box in value.reads)
            ),
            tuple(
                dict.fromkeys(box for value in values for box in value.writes)
            ),
            any(value.full_read for value in values),
            any(value.full_write for value in values),
            all(value.exact for value in values),
        )
        for symbol, values in sorted(
            by_symbol.items(), key=lambda value: value[0].id
        )
    )


def _build_unit(region: ParallelRegion, invariants: frozenset[Symbol]) -> Unit:
    """
    Build the unit of the region: the region with the footprints of its arrays.

    The footprints cover the arrays that the region reads and writes.
    `invariants` holds the symbols whose values the host holds when the region
    starts and the region keeps.
    """
    accesses: list[Footprint] = []
    # Even a store indexed only by j may skip a row if its i loop is empty.
    varying = any(
        depends_on_outer(region.loops, axis)
        for axis in range(len(region.loops))
    )

    # A same-point read after an unconditional assignment in this iteration
    # consumes the value just produced by the kernel, not an incoming replica.
    # Keep exact expressions, not bounding boxes: reversed/shifted accesses can
    # cover the same rectangle while reading different iteration values.
    defined_points: list[ArrayAccess] = []

    def record_access(
        access: ArrayAccess,
        kind: str,
        definitions: Mapping[Symbol, Expr],
        conditional: bool,
        unknown: bool,
    ) -> None:
        """
        Record the footprint of one access; `kind` is "read" or "write".

        `conditional` marks an access inside an IF, and `unknown` one inside a
        loop of the region's body or in its header, which gets no box.
        """
        access = substitute_reads(access, definitions)
        box = (
            None
            if unknown
            else _find_access_box(access, region.loops, invariants)
        )
        is_read = kind == "read"
        if (
            is_read
            and not conditional
            and not unknown
            and box
            and access in defined_points
        ):
            return

        accesses.append(
            Footprint(
                symbol=access.symbol,
                reads=(box,) if is_read and box else (),
                writes=(box,) if not is_read and box else (),
                full_read=is_read and box is None,
                full_write=not is_read and box is None,
                exact=box is not None and not conditional and not varying,
            )
        )
        if (
            not is_read
            and not conditional
            and not unknown
            and box
            and access not in defined_points
        ):
            defined_points.append(access)

    def record_reads(
        expression: Expr,
        definitions: Mapping[Symbol, Expr],
        conditional: bool,
        unknown: bool,
    ) -> None:
        for node in walk_expr(expression):
            if isinstance(node, ArrayAccess):
                record_access(node, "read", definitions, conditional, unknown)

    def visit(
        block: Block,
        definitions: Mapping[Symbol, Expr],
        conditional: bool = False,
        unknown: bool = False,
    ) -> dict[Symbol, Expr]:
        definitions = dict(definitions)
        for statement in block.statements:
            if isinstance(statement, Assignment):
                record_reads(statement.value, definitions, conditional, unknown)
                if isinstance(statement.target, ArrayAccess):
                    for expression in statement.target.indices:
                        record_reads(
                            expression, definitions, conditional, unknown
                        )
                    record_access(
                        statement.target,
                        "write",
                        definitions,
                        conditional,
                        unknown,
                    )
                else:
                    symbol = statement.target.symbol

                    # Retire only points whose resolved coordinates depend on
                    # the changed scalar.
                    # Unrelated numerical temporaries do not erase an earlier
                    # same-iteration array definition.
                    defined_points[:] = [
                        point
                        for point in defined_points
                        if symbol not in list_referenced_symbols(point)
                    ]

                    value = substitute_reads(statement.value, definitions)

                    # Only scalar integer expressions can affect physical maps.
                    if (
                        symbol.dtype is ScalarType.INTEGER
                        and _find_index_terms(
                            value,
                            {
                                loop.iterator: axis
                                for axis, loop in enumerate(region.loops)
                            },
                            invariants,
                        )
                        is not None
                    ):
                        definitions[symbol] = value
                    else:
                        definitions.pop(symbol, None)
            elif isinstance(statement, If):
                defined_points.clear()
                record_reads(
                    statement.condition, definitions, conditional, unknown
                )
                visit(statement.then_body, definitions, True, unknown)
                visit(statement.else_body, definitions, True, unknown)
                for symbol in block_writes(statement.then_body) | block_writes(
                    statement.else_body
                ):
                    definitions.pop(symbol, None)
                defined_points.clear()
            else:
                defined_points.clear()
                for expression in statement.list_header_expressions():
                    record_reads(expression, definitions, conditional, True)
                visit(statement.body, definitions, conditional, True)
                for symbol in block_writes(Block((statement,))):
                    definitions.pop(symbol, None)
                defined_points.clear()
        return definitions

    visit(region.body, {})
    return Unit(region, _merge_footprints(accesses))


def find_protected_scalar_inputs(
    region: ParallelRegion, dummy_arguments: frozenset[Symbol]
) -> set[Symbol]:
    """
    Find inputs the numerical value ABI would read before native control.

    The inputs are scalars among `dummy_arguments`, those of the entry.
    Positive queries imply an active mapped domain, so its headers and straight
    body statements must already require their inputs. IF branches and
    sequential loop bodies may never execute; their exclusive inputs must remain
    behind the original native guards. This intentionally avoids reasoning about
    predicates or proving that a sequential loop executes at least once.
    """

    def collect_inputs(statements: Iterable[Statement]) -> set[Symbol]:
        return {
            node.symbol
            for statement in statements
            for expression in list_read_expressions(statement)
            for node in walk_expr(expression)
            if isinstance(node, Reference)
            and node.symbol in dummy_arguments
            and not node.symbol.rank
        }

    top = region.body.statements

    # The statements inside the IF branches and loops of the top level: each
    # walk starts at its top statement.
    nested = [
        inner
        for statement in top
        for inner in islice(walk_statements(Block((statement,))), 1, None)
    ]

    return {
        symbol
        for symbol in collect_inputs(nested)
        - collect_inputs((*region.loops, *top))
        if not symbol.by_value
    }
