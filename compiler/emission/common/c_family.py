"""Render scalar types, expressions, and statements shared by C++ and CUDA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from compiler.analysis.semantics import check_expression_type
from compiler.emission.common.abi import AbiArgument, name_dimension
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    CompilationError,
    Expr,
    IntrinsicCall,
    Literal,
    Reference,
    ScalarType,
    Size,
    Symbol,
    Unary,
    list_referenced_symbols,
)
from compiler.ir.integers import parse_integer_literal, write_integer
from compiler.ir.intrinsics import REAL_MATH

if TYPE_CHECKING:
    from compiler.ir import RegionAddressing


class TypeNames(NamedTuple):
    """
    What a scalar type is called in C++, by the runtime and in a Fortran
    interface to C.
    """

    cpp: str
    runtime: str
    fortran: str


TYPE_NAMES = {
    ScalarType.INTEGER: TypeNames(
        "int", "FORT_SCOPE_INTEGER32", "integer(c_int)"
    ),
    ScalarType.REAL: TypeNames("double", "FORT_SCOPE_REAL64", "real(c_double)"),
    ScalarType.REAL32: TypeNames("float", "FORT_SCOPE_REAL32", "real(c_float)"),
    ScalarType.LOGICAL: TypeNames(
        "bool", "FORT_SCOPE_LOGICAL", "logical(c_bool)"
    ),
}


def name_cpp_type(symbol: Symbol) -> str:
    return TYPE_NAMES[symbol.dtype].cpp


def render_cpp_declaration(
    argument: AbiArgument, *, read_only: bool = False
) -> str:
    """
    Render the parameter of a kernel or a host worker that takes the argument.

    For an array of REAL(8) with INTENT(IN) whose C++ name is ``fort_v0_a``:
    ``const double* __restrict__ fort_v0_a``.
    With ``read_only`` the parameter is ``const``: a value, or the data that
    an array's pointer points to.
    An array with INTENT(IN) points to ``const`` data in any case.
    """
    const = "const " if read_only else ""
    if argument.dimension is not None:
        return f"{const}std::size_t {argument.name}"
    if argument.symbol.rank:
        if argument.symbol.intent == "in":
            const = "const "

        # A restrict promise constrains only elements that are modified
        # through some pointer while the function runs.
        # Each way that two pointers can reach one element keeps it:
        # - Pointers to one array that nothing writes may share it, such as
        #   an INTENT(IN) array that two members of a merged kernel read.
        # - Two members of a merged kernel take their own pointers to an
        #   array that one of them writes.
        #   The runtime refuses the merged launch where the section that one
        #   member writes meets one that another reads or writes.
        #   The members then run their own kernels.
        # - Two arrays of one function never share an element that either
        #   writes.
        #   Registrations that overlap must be one canonical buffer.
        #   An Entry refuses one buffer passed for two arrays where it writes
        #   either, with FORT_SCOPE_ALIAS.
        return f"{const}{name_cpp_type(argument.symbol)}* __restrict__ {argument.name}"
    return f"{const}{name_cpp_type(argument.symbol)} {argument.name}"


def name_wide_iterator(symbol: Symbol) -> str:
    """
    Name the ``long long`` copy of a loop variable that wide subscripts read.
    """
    return f"fort_internal_wide{symbol.id}"


# The C operators of the Fortran ones that C writes differently.
C_OPERATORS = {
    ".and.": "&&",
    ".or.": "||",
    ".eqv.": "==",
    ".neqv.": "!=",
    "/=": "!=",
}

# The binary operators of C++ code.
_C_BINARY = frozenset(
    {"+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=", "&&", "||"}
)

# The intrinsics that ``runtime/numeric.hpp`` implements; NOT is its
# ``complement``, as C++ reserves the word.
_NUMERIC_HELPERS = frozenset(
    {
        "min",
        "max",
        "mod",
        "modulo",
        "sign",
        "dim",
        "merge",
        "nint",
        "floor",
        "ceiling",
        "btest",
        "ibset",
        "ibclr",
        "iand",
        "ior",
        "ieor",
        "not",
        "ishft",
    }
)


def _render_wide_literal(value: str) -> str:
    """
    Render an INTEGER literal as a ``long long``, such as ``7LL``.

    Signed literals can occur in manually constructed IR: parentheses keep a
    surrounding unary minus from becoming C++ decrement, as in ``(-7LL)``.
    """
    number = parse_integer_literal(value)
    return f"({number}LL)" if number < 0 else f"{number}LL"


def render_wide_condition(expression: Expr) -> str:
    """
    Render an assumption in 64-bit signed arithmetic.

    An assumption is an integer or boolean expression; the wide arithmetic
    avoids 32-bit overflow.
    """
    if isinstance(expression, Literal):
        if expression.dtype is ScalarType.INTEGER:
            return _render_wide_literal(expression.value)
        return render_expression(expression)
    if isinstance(expression, (Reference, Size, ArrayAccess)):
        return f"static_cast<long long>({render_expression(expression)})"
    if isinstance(expression, Unary):
        operator = (
            "!" if expression.operator == ".not." else expression.operator
        )
        return f"({operator}({render_wide_condition(expression.operand)}))"
    if isinstance(expression, Binary):
        operator = C_OPERATORS.get(expression.operator, expression.operator)
        if operator in _C_BINARY:
            return f"({render_wide_condition(expression.left)} {operator} {render_wide_condition(expression.right)})"
    return f"static_cast<long long>({render_expression(expression)})"


def render_query_expression(expression: Expr) -> str:
    """
    Render a bound of a section that the footprints hold.

    The C++ expression computes in exact integer arithmetic
    (``offload::Wide``).
    """
    if isinstance(expression, Literal):
        return f"offload::Wide({parse_integer_literal(expression.value)}LL)"
    if isinstance(expression, Reference):
        return f"offload::Wide({expression.symbol.cpp_name})"
    if isinstance(expression, Size):
        return f"offload::Wide({name_dimension(expression.symbol, expression.dimension)})"
    if isinstance(expression, Unary):
        return f"({expression.operator}{render_query_expression(expression.operand)})"
    if isinstance(expression, Binary):
        left, right = (
            render_query_expression(expression.left),
            render_query_expression(expression.right),
        )
        if expression.operator == "/":
            return f"offload::quotient({left}, {right})"
        return f"({left} {expression.operator} {right})"
    if isinstance(expression, IntrinsicCall) and expression.name.lower() in {
        "min",
        "max",
    }:
        name = (
            "offload::least"
            if expression.name.lower() == "min"
            else "offload::greatest"
        )
        return f"{name}({{{', '.join(render_query_expression(v) for v in expression.arguments)}}})"
    raise ValueError(f"Unsafe cost expression: {expression!r}")


def _render_wide_expression(
    expression: Expr, addressing: RegionAddressing
) -> str:
    """
    Render a proved subscript in one signed wide type, preserving its tree.
    """
    if (
        isinstance(expression, Literal)
        and expression.dtype is ScalarType.INTEGER
    ):
        return _render_wide_literal(expression.value)
    if (
        isinstance(expression, Reference)
        and expression.symbol in addressing.wide_iterators
    ):
        return name_wide_iterator(expression.symbol)
    if isinstance(expression, (Reference, Size, ArrayAccess)):
        # SIZE conversions and integer loads retain their source value type.
        # Nested array subscripts can independently consume their own decisions.
        return f"static_cast<long long>({render_expression(expression, addressing=addressing)})"
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        return f"({expression.operator}{_render_wide_expression(expression.operand, addressing)})"
    if isinstance(expression, Binary) and expression.operator in {
        "+",
        "-",
        "*",
        "/",
    }:
        left = _render_wide_expression(expression.left, addressing)
        right = _render_wide_expression(expression.right, addressing)
        return f"({left} {expression.operator} {right})"
    if (
        isinstance(expression, IntrinsicCall)
        and expression.dtype is ScalarType.INTEGER
    ):
        names = {"min": "minimum", "max": "maximum", "abs": "absolute"}
        name = names.get(expression.name.lower())
        if name is not None:
            arguments = ", ".join(
                _render_wide_expression(argument, addressing)
                for argument in expression.arguments
            )
            return f"::generated_kernels::numeric::{name}({arguments})"
    raise TypeError(
        f"Unsupported proved-wide subscript: {type(expression).__name__}"
    )


def _render_subscript(
    expression: Expr, addressing: RegionAddressing | None
) -> str:
    if addressing is not None and any(
        decision.expression == expression and decision.mode == "wide"
        for decision in addressing.decisions
    ):
        return _render_wide_expression(expression, addressing)
    return render_expression(expression, addressing=addressing)


def render_expression(
    expression: Expr, *, addressing: RegionAddressing | None = None
) -> str:
    """
    Render an expression as C++.

    ``a(i) + 1`` becomes ``(fort_v0_a[F_IDX(fort_v1_i, fort_v0_a_dim1)] + 1)``,
    where ``fort_v0_a`` and ``fort_v1_i`` are the C++ names of ``a`` and ``i``.

    With ``addressing``, a subscript that it decided to compute wide is
    rendered in ``long long``.
    """
    if isinstance(expression, Literal):
        if expression.dtype is ScalarType.LOGICAL:
            return (
                "true"
                if expression.value.lower() in {".true.", "true"}
                else "false"
            )
        if expression.dtype is ScalarType.INTEGER:
            # Fortran integer literals are decimal even with leading zeros.
            value = parse_integer_literal(expression.value)
            return write_integer(value)

        # The frontend normalizes literals; accepting Fortran's exponent letter
        # ``d`` here also makes standalone construction of the public IR
        # convenient.
        value = (
            expression.value.split("_", 1)[0]
            .replace("d", "e")
            .replace("D", "e")
        )
        return value + "f" if expression.dtype is ScalarType.REAL32 else value
    if isinstance(expression, Reference):
        return expression.symbol.cpp_name
    if isinstance(expression, Size):
        return f"static_cast<int>({name_dimension(expression.symbol, expression.dimension)})"
    if isinstance(expression, ArrayAccess):
        values = [
            _render_subscript(index, addressing) for index in expression.indices
        ]
        values.extend(
            name_dimension(expression.symbol, dim)
            for dim in range(1, expression.symbol.rank + 1)
        )
        return f"{expression.symbol.cpp_name}[F_IDX({', '.join(values)})]"
    if isinstance(expression, IntrinsicCall):
        intrinsic = expression.name.lower()
        arguments = [
            render_expression(arg, addressing=addressing)
            for arg in expression.arguments
        ]
        if intrinsic in {"real", "int", "dble"}:
            return f"static_cast<{TYPE_NAMES[expression.dtype].cpp}>({arguments[0]})"
        if intrinsic in _NUMERIC_HELPERS:
            name = {
                "min": "minimum",
                "max": "maximum",
                "not": "complement",
            }.get(intrinsic, intrinsic)
            first = expression.arguments[0]
            while isinstance(first, Unary) and first.operator in {"+", "-"}:
                first = first.operand
            if (
                intrinsic in {"min", "max"}
                and len(expression.arguments) == 2
                and expression.dtype in {ScalarType.REAL, ScalarType.REAL32}
                and isinstance(first, Literal)
            ):
                name += "_constant_first"
            if intrinsic in {"nint", "floor", "ceiling"}:
                arguments = arguments[:1]
            return (
                f"::generated_kernels::numeric::{name}({', '.join(arguments)})"
            )
        if intrinsic == "abs":
            name = "abs" if expression.dtype is ScalarType.INTEGER else "fabs"
        elif intrinsic in REAL_MATH or intrinsic in {"atan2", "pow", "hypot"}:
            name = intrinsic
        else:
            raise CompilationError(
                f"unsupported emission intrinsic: {intrinsic}"
            )

        if expression.dtype is ScalarType.REAL32:
            name += "f"
        return f"::{name}({', '.join(arguments)})"
    if isinstance(expression, Unary):
        operator = (
            "!" if expression.operator == ".not." else expression.operator
        )
        return f"({operator}({render_expression(expression.operand, addressing=addressing)}))"
    if isinstance(expression, Binary):
        operator = C_OPERATORS.get(expression.operator, expression.operator)
        if operator not in _C_BINARY:
            raise CompilationError(
                f"unsupported emission operator: {expression.operator}"
            )

        divide = (
            operator == "/"
            and list_referenced_symbols(expression.right)
            and check_expression_type(expression, None)
            in {ScalarType.REAL, ScalarType.REAL32}
        )
        left = render_expression(expression.left, addressing=addressing)
        right = render_expression(expression.right, addressing=addressing)
        return (
            f"::generated_kernels::numeric::divide({left}, {right})"
            if divide
            else f"({left} {operator} {right})"
        )
    raise CompilationError(
        f"unsupported IR expression: {type(expression).__name__}"
    )


def render_assignment(
    assignment: Assignment, *, addressing: RegionAddressing | None = None
) -> str:
    return (
        f"{render_expression(assignment.target, addressing=addressing)} = "
        f"{render_expression(assignment.value, addressing=addressing)};"
    )


def indent(lines: Sequence[str], depth: int = 1) -> list[str]:
    return ["    " * depth + line if line else "" for line in lines]
