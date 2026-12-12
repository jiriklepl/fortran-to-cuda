"""
Conservative default-INTEGER ranges without parser or dependence-engine facts.

An expression is safe to widen only when every arithmetic intermediate fits the
source kind. Loads and SIZE remain int-valued leaves: widening their consumers
never changes the evaluation of their subscripts or extent conversions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from compiler.ir import (
    ArrayAccess,
    Binary,
    Expr,
    IntegerRange,
    IntrinsicCall,
    Literal,
    Loop,
    Reference,
    ScalarType,
    Size,
    Symbol,
    Unary,
)
from compiler.ir.integers import (
    INTEGER_MAX,
    INTEGER_MIN,
    parse_integer_literal,
    truncate_quotient,
)

FULL_INTEGER_RANGE = IntegerRange(INTEGER_MIN, INTEGER_MAX)


@dataclass(frozen=True)
class RangeProof:
    """The range of an INTEGER expression, or why none is proved."""

    # The values that the expression can take.
    # None when the range is not proved.
    interval: IntegerRange | None

    # Why the range is proved or why it is not.
    reason: str


def _prove_fits(lower: int, upper: int, operation: str) -> RangeProof:
    """
    Prove that the range from `lower` to `upper` fits default INTEGER.

    `operation` names what computed the range, for the reason of a failure.
    """
    if lower < INTEGER_MIN or upper > INTEGER_MAX:
        return RangeProof(None, f"{operation} may overflow default INTEGER")
    return RangeProof(
        IntegerRange(lower, upper),
        "all integer intermediates fit default INTEGER",
    )


def prove_range(
    expression: Expr, iterator_ranges: Mapping[Symbol, IntegerRange]
) -> RangeProof:
    """
    Bound this arithmetic tree, without propagating assignments or predicates.

    For `i + 1` where `iterator_ranges` gives `i` the range 1 to 10: 2 to 11.

    A scalar that `iterator_ranges` does not name can be any INTEGER. The
    interval of the proof is None when a step of the arithmetic may overflow
    default INTEGER or is not one this proof knows.
    """
    if isinstance(expression, Literal):
        if expression.dtype is not ScalarType.INTEGER:
            return RangeProof(None, "non-integer expression")

        value = parse_integer_literal(expression.value)
        return _prove_fits(value, value, "literal")

    if isinstance(expression, Reference):
        if (
            expression.symbol.dtype is not ScalarType.INTEGER
            or expression.symbol.rank
        ):
            return RangeProof(None, "non-integer expression")

        interval = iterator_ranges.get(expression.symbol, FULL_INTEGER_RANGE)
        return _prove_fits(interval.lower, interval.upper, "reference")

    if isinstance(expression, Size):
        return RangeProof(
            FULL_INTEGER_RANGE, "SIZE retains its source INTEGER conversion"
        )

    if isinstance(expression, ArrayAccess):
        if expression.symbol.dtype is not ScalarType.INTEGER:
            return RangeProof(None, "non-integer expression")
        return RangeProof(
            FULL_INTEGER_RANGE, "array load retains its source INTEGER value"
        )

    if isinstance(expression, Unary):
        if expression.operator not in {"+", "-"}:
            return RangeProof(None, "unsupported integer unary operator")

        operand = prove_range(expression.operand, iterator_ranges)
        if operand.interval is None:
            return operand

        lower, upper = operand.interval.lower, operand.interval.upper
        return (
            _prove_fits(-upper, -lower, "unary minus")
            if expression.operator == "-"
            else operand
        )

    if isinstance(expression, Binary):
        if expression.operator not in {"+", "-", "*", "/"}:
            return RangeProof(None, "unsupported integer binary operator")

        left = prove_range(expression.left, iterator_ranges)
        right = prove_range(expression.right, iterator_ranges)
        if left.interval is None:
            return left
        if right.interval is None:
            return right

        a, b = left.interval, right.interval
        if expression.operator == "+":
            return _prove_fits(a.lower + b.lower, a.upper + b.upper, "addition")
        if expression.operator == "-":
            return _prove_fits(
                a.lower - b.upper, a.upper - b.lower, "subtraction"
            )
        if expression.operator == "*":
            products = [
                x * y for x in (a.lower, a.upper) for y in (b.lower, b.upper)
            ]
            return _prove_fits(min(products), max(products), "multiplication")

        if b.lower <= 0 <= b.upper:
            return RangeProof(None, "division denominator may be zero")
        if a.lower == INTEGER_MIN and b.lower <= -1 <= b.upper:
            return RangeProof(None, "division may overflow at INTEGER_MIN / -1")

        quotients = [
            truncate_quotient(x, y)
            for x in (a.lower, a.upper)
            for y in (b.lower, b.upper)
        ]
        return _prove_fits(min(quotients), max(quotients), "division")

    if isinstance(expression, IntrinsicCall):
        if expression.dtype is not ScalarType.INTEGER:
            return RangeProof(None, "non-integer intrinsic")

        arguments = [
            prove_range(argument, iterator_ranges)
            for argument in expression.arguments
        ]
        for argument in arguments:
            if argument.interval is None:
                return argument

        intervals = [
            argument.interval
            for argument in arguments
            if argument.interval is not None
        ]
        name = expression.name.lower()
        if name == "abs" and len(intervals) == 1:
            value = intervals[0]
            lower = (
                0
                if value.lower <= 0 <= value.upper
                else min(abs(value.lower), abs(value.upper))
            )
            return _prove_fits(
                lower, max(abs(value.lower), abs(value.upper)), "ABS"
            )
        if name in {"min", "max"} and len(intervals) >= 2:
            select = min if name == "min" else max
            return _prove_fits(
                select(value.lower for value in intervals),
                select(value.upper for value in intervals),
                name.upper(),
            )
        return RangeProof(None, "unsupported integer intrinsic")

    return RangeProof(None, "unsupported integer expression")


def bound_iterator_range(loop: Loop) -> IntegerRange:
    """
    Bound the values that the iterator of a mapped loop takes in its iterations.

    For `do i = 2, 10, 3`: 2 to 8.

    The header stays in the IR as it is, with all its evaluation. Each header
    expression denotes a source-width snapshot. If its arithmetic cannot be
    proved safe, no tighter facts than its resulting INTEGER type are assumed.
    Empty domains deliberately receive no refinement: a loop known to run no
    iteration gets the full INTEGER range.
    """
    lower = prove_range(loop.lower, {}).interval or FULL_INTEGER_RANGE
    upper = prove_range(loop.upper, {}).interval or FULL_INTEGER_RANGE
    step = loop.make_step_expression()
    stride = prove_range(step, {}).interval or FULL_INTEGER_RANGE

    # Constant bounds and a constant stride give the iterations exactly.
    if (
        lower.lower == lower.upper
        and upper.lower == upper.upper
        and stride.lower == stride.upper
    ):
        start, stop, increment = lower.lower, upper.lower, stride.lower
        if (
            increment == 0
            or (increment > 0 and start > stop)
            or (increment < 0 and start < stop)
        ):
            return FULL_INTEGER_RANGE

        count = (stop - start) // increment
        last = start + count * increment
        return IntegerRange(min(start, last), max(start, last))

    if stride.lower > 0:
        low, high = lower.lower, upper.upper
    elif stride.upper < 0:
        low, high = upper.lower, lower.upper
    else:
        low, high = min(lower.lower, upper.lower), max(lower.upper, upper.upper)
    return IntegerRange(low, high) if low <= high else FULL_INTEGER_RANGE
