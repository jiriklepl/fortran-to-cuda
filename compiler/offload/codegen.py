"""Checked wide-arithmetic query expressions for generated entries."""

from __future__ import annotations

from compiler.emission.common.abi import dimension_name
from compiler.ir import Binary, Expr, IntrinsicCall, Literal, Reference, Size, Unary
from compiler.ir.integers import integer_literal


def query_expression(expression: Expr) -> str:
    """Exact integer arithmetic for analyzer-approved physical/bound expressions (``offload::Wide``)."""
    if isinstance(expression, Literal):
        return f"offload::Wide({integer_literal(expression.value)}LL)"
    if isinstance(expression, Reference):
        return f"offload::Wide({expression.symbol.cpp_name})"
    if isinstance(expression, Size):
        return f"offload::Wide({dimension_name(expression.symbol, expression.dimension)})"
    if isinstance(expression, Unary):
        return f"({expression.operator}{query_expression(expression.operand)})"
    if isinstance(expression, Binary):
        left, right = query_expression(expression.left), query_expression(expression.right)
        return f"offload::quotient({left}, {right})" if expression.operator == "/" else f"({left} {expression.operator} {right})"
    if isinstance(expression, IntrinsicCall) and expression.name.lower() in {"min", "max"}:
        name = "offload::least" if expression.name.lower() == "min" else "offload::greatest"
        return f"{name}({{{', '.join(query_expression(v) for v in expression.arguments)}}})"
    raise ValueError(f"Unsafe cost expression: {expression!r}")
