"""
Checked constants for the compiler's default INTEGER (signed 32-bit) ABI.

This models compile-time expressions only. Unknown runtime values stay unknown;
no arithmetic is reassociated, widened, or replaced with wrapping arithmetic.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import NamedTuple

from .nodes import (
    ARITHMETIC_OPERATORS,
    ArrayAccess,
    Binary,
    CompilationError,
    Expr,
    IntrinsicCall,
    Literal,
    Reference,
    ScalarType,
    Size,
    SourceLocation,
    Unary,
)

INTEGER_MIN = -(1 << 31)
INTEGER_MAX = (1 << 31) - 1


def fits_integer(value: int) -> bool:
    """Tell whether a value is one of the default INTEGER's."""
    return INTEGER_MIN <= value <= INTEGER_MAX


def make_integer(value: int) -> Literal:
    """Make the default INTEGER literal of a value."""
    return Literal(str(value), ScalarType.INTEGER)


def write_integer(value: int) -> str:
    """
    Write a default INTEGER value as an expression of Fortran or C.

    The most negative one has no literal: it is written
    ``(-2147483647 - 1)``.
    """
    return f"(-{INTEGER_MAX} - 1)" if value == INTEGER_MIN else str(value)


def _check_integer(
    value: int, location: SourceLocation | None, *, literal: bool = False
) -> int:
    """
    Check that a value is one of the default INTEGER's, and return it.

    ``literal`` tells whether the value is that of a literal or of a constant
    expression, which the error says.
    """
    if not INTEGER_MIN <= value <= INTEGER_MAX:
        reason = (
            "literal is out of range"
            if literal
            else "constant expression overflows"
        )
        raise CompilationError(
            f"default INTEGER {reason} [{INTEGER_MIN}, {INTEGER_MAX}]", location
        )
    return value


def parse_integer_literal(
    value: str,
    location: SourceLocation | None = None,
    *,
    source_token: bool = False,
) -> int:
    """
    Parse the text of a decimal default INTEGER literal and check its value.

    A source token (``source_token``) is unsigned: a sign in the source is a
    unary operator around the literal. Text that is no decimal integer, a
    signed source token and a value out of range raise ``CompilationError``.
    """
    try:
        result = int(value, 10)
    except ValueError as error:
        raise CompilationError(
            "invalid default INTEGER literal", location
        ) from error

    if source_token and result < 0:
        raise CompilationError(
            "default INTEGER source literal must be unsigned", location
        )
    return _check_integer(result, location, literal=True)


def truncate_quotient(left: int, right: int) -> int:
    """
    Divide as INTEGER division does: truncate the quotient toward zero.

    Python's ``//`` rounds down, so ``-7 // 2`` is -4 where this gives -3.
    """
    quotient = abs(left) // abs(right)
    return -quotient if (left < 0) != (right < 0) else quotient


class LinearTerms[Term: Hashable](NamedTuple):
    """
    An INTEGER expression as a constant and integer multiples of terms, each a
    part whose value is not known.
    """

    terms: dict[Term, int]
    constant: int


def _scale[Term: Hashable](
    value: LinearTerms[Term], factor: int
) -> LinearTerms[Term]:
    return LinearTerms(
        {
            term: coefficient * factor
            for term, coefficient in value.terms.items()
            if coefficient * factor
        },
        value.constant * factor,
    )


def _sum[Term: Hashable](
    left: LinearTerms[Term], right: LinearTerms[Term]
) -> LinearTerms[Term]:
    terms = dict(left.terms)
    for term, coefficient in right.terms.items():
        terms[term] = terms.get(term, 0) + coefficient
    return LinearTerms(
        {
            term: coefficient
            for term, coefficient in terms.items()
            if coefficient
        },
        left.constant + right.constant,
    )


def collect_linear_terms[Term: Hashable](
    expression: Expr,
    leaf: Callable[[Expr], LinearTerms[Term] | None],
    binary_operators: frozenset[str] = ARITHMETIC_OPERATORS,
) -> LinearTerms[Term] | None:
    """
    Collect the linear terms of an INTEGER expression, to compare and cancel.

    For ``2 * (i + 1) - i``, where ``leaf`` gives the constants and ``i`` as a
    term, they are ``LinearTerms({i: 1}, 2)``. Returns None where a part of the
    expression has none.

    Signs, sums, differences, products with a constant and quotients of
    constants combine the terms of their operands; ``leaf`` gives those of every
    other part. This only reasons about values: nothing that runs is
    reassociated.

    Omit an operator from ``binary_operators`` to let ``leaf`` handle it
    before cancellation in its operands.
    """
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        operand = collect_linear_terms(
            expression.operand, leaf, binary_operators
        )
        return (
            None
            if operand is None
            else _scale(operand, -1 if expression.operator == "-" else 1)
        )

    if (
        isinstance(expression, Binary)
        and expression.operator in binary_operators
    ):
        left = collect_linear_terms(expression.left, leaf, binary_operators)
        right = (
            None
            if left is None
            else collect_linear_terms(expression.right, leaf, binary_operators)
        )
        if left is not None and right is not None:
            if expression.operator in {"+", "-"}:
                return _sum(
                    left,
                    _scale(right, -1) if expression.operator == "-" else right,
                )
            if expression.operator == "*" and not left.terms:
                return _scale(right, left.constant)
            if expression.operator == "*" and not right.terms:
                return _scale(left, right.constant)
            if (
                expression.operator == "/"
                and not left.terms
                and not right.terms
                and right.constant
            ):
                return LinearTerms(
                    {}, truncate_quotient(left.constant, right.constant)
                )
    return leaf(expression)


def evaluate_integer(
    expression: Expr, location: SourceLocation | None = None
) -> int | None:
    """
    Evaluate integer constants and check every subtree, even beneath unknowns.

    Returns the value of a constant INTEGER expression, and None for any other
    expression. A constant that overflows the default INTEGER, a literal out
    of its range and an INTEGER division by a constant zero raise
    ``CompilationError`` at ``location``.

    The internal type flag distinguishes an unknown integer from a real operand:
    ``n / 0`` is invalid integer division, while ``real_value / 0`` is not an
    integer operation. All children are visited before a parent is considered.
    """

    def visit(node: Expr) -> tuple[bool, int | None]:
        if isinstance(node, Literal):
            integer = node.dtype is ScalarType.INTEGER
            return integer, parse_integer_literal(
                node.value, location
            ) if integer else None
        if isinstance(node, Reference):
            return node.symbol.dtype is ScalarType.INTEGER, None
        if isinstance(node, Size):
            return True, None
        if isinstance(node, ArrayAccess):
            for index in node.indices:
                visit(index)
            return node.symbol.dtype is ScalarType.INTEGER, None
        if isinstance(node, Unary):
            integer, value = visit(node.operand)
            if not integer or node.operator not in {"+", "-"}:
                return False, None
            if value is None:
                return True, None
            return True, _check_integer(
                -value if node.operator == "-" else value, location
            )
        if isinstance(node, Binary):
            left_integer, left = visit(node.left)
            right_integer, right = visit(node.right)
            if not (left_integer and right_integer) or node.operator not in {
                "+",
                "-",
                "*",
                "/",
            }:
                return False, None
            if node.operator == "/" and right == 0:
                raise CompilationError(
                    "default INTEGER division by zero", location
                )

            if left is None or right is None:
                return True, None

            if node.operator == "+":
                value = left + right
            elif node.operator == "-":
                value = left - right
            elif node.operator == "*":
                value = left * right
            else:
                value = truncate_quotient(left, right)
            return True, _check_integer(value, location)
        if isinstance(node, IntrinsicCall):
            arguments = [visit(argument)[1] for argument in node.arguments]
            integer = node.dtype is ScalarType.INTEGER
            name = node.name.lower()
            if (
                integer
                and name in {"mod", "modulo"}
                and len(arguments) == 2
                and arguments[1] == 0
            ):
                raise CompilationError(
                    "default INTEGER division by zero", location
                )

            if not integer or any(value is None for value in arguments):
                return integer, None

            arguments = [value for value in arguments if value is not None]
            if name == "abs" and len(arguments) == 1:
                value = abs(arguments[0])
            elif name in {"min", "max"} and len(arguments) >= 2:
                value = (min if name == "min" else max)(arguments)
            elif name in {"mod", "modulo"} and len(arguments) == 2:
                a, p = arguments
                value = (
                    a % p
                    if name == "modulo"
                    else (abs(a) % abs(p)) * (-1 if a < 0 else 1)
                )
            elif name == "sign" and len(arguments) == 2:
                value = abs(arguments[0]) * (-1 if arguments[1] < 0 else 1)
            elif name == "dim" and len(arguments) == 2:
                value = max(arguments[0] - arguments[1], 0)
            elif name == "int" and len(arguments) in {1, 2}:
                value = arguments[0]
            else:
                return integer, None
            return True, _check_integer(value, location)
        return False, None

    return visit(expression)[1]
