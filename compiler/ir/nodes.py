"""
Immutable computation IR shared by lowering, analysis, and code generation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from operator import attrgetter
from pathlib import PurePath
from typing import overload

# The length a symbol's name in the generated code is kept within: the Fortran C
# interface allows 63 characters, of which the "_handle" suffix that the names
# of arrays share takes seven.
_NAME_LENGTH = 56


class ScalarType(Enum):
    INTEGER = "integer"
    REAL = "real"
    REAL32 = "real32"
    LOGICAL = "logical"


@dataclass(frozen=True)
class FileLine:
    """
    A line of a source file.
    """

    path: str
    line: int = 1

    def drop_folder(self) -> FileLine:
        """Keep the name of the file alone, as ``cdu.f90``."""
        return replace(self, path=PurePath(self.path).name)


@dataclass(frozen=True)
class InlinedThroughCall:
    """
    One call of an inlined-through chain.

    For example ``CDU at cdu.f90:128 -> CDUadv``: caller ``CDU``, callee
    ``CDUadv``.
    """

    caller: str
    call_file_line: FileLine
    callee: str

    def __str__(self) -> str:
        file_line = self.call_file_line
        return (
            f"{self.caller} at {file_line.path}:{file_line.line}"
            f" -> {self.callee}"
        )


@dataclass(frozen=True)
class SourceLocation:
    file_line: FileLine

    # The inlined-through chain of the line, the outermost call first.
    # Empty for a line of the entry itself.
    inlined_through_chain: tuple[InlinedThroughCall, ...]

    def __str__(self) -> str:
        origin = f"{self.file_line.path}:{self.file_line.line}"
        if not self.inlined_through_chain:
            return origin

        calls = " -> ".join(str(call) for call in self.inlined_through_chain)
        return f"{origin} (inlined through {calls})"

    def drop_folders(self) -> SourceLocation:
        """Keep the names of its files alone, without their folders."""
        return SourceLocation(
            self.file_line.drop_folder(),
            tuple(
                replace(call, call_file_line=call.call_file_line.drop_folder())
                for call in self.inlined_through_chain
            ),
        )

    def get_entry_file_line(self) -> FileLine:
        """
        Get the line of the entry that leads to this location.

        For ``cdu.f90:40 (inlined through CDU at cdu.f90:128 -> CDUadv)``, that
        is ``cdu.f90:128``.
        """
        if not self.inlined_through_chain:
            return self.file_line

        outermost_call = self.inlined_through_chain[0]
        return outermost_call.call_file_line


class CompilationError(Exception):
    def __init__(self, message: str, location: SourceLocation | None = None):
        self.message = message
        self.location = location
        super().__init__(f"{location}: {message}" if location else message)


@dataclass(frozen=True)
class PrivateArrayOrigin:
    """
    Which element of a private array a scalarized symbol holds.

    ``group_id`` is local to the lowered function, including its inlined helper
    activations. Bounds describe the original declared storage, before a
    helper's dummy association rebases coordinates. This origin proves no
    numerical legality.
    """

    group_id: int
    bounds: tuple[tuple[int, int], ...]
    element_offset: int


@dataclass(frozen=True)
class Symbol:
    id: int
    name: str
    dtype: ScalarType
    rank: int = 0
    intent: str | None = None

    # Whether the symbol is a dummy argument of the entry.
    parameter: bool = False

    # The origin must not change numerical symbol identity or legality.
    private_array_origin: PrivateArrayOrigin | None = field(
        default=None, compare=False
    )

    # VALUE scalar dummies are defined on entry, including on untaken paths.
    by_value: bool = False

    @property
    def cpp_name(self) -> str:
        # The identity prefix prevents truncation collisions even for long,
        # similarly named arrays.
        prefix = f"fort_v{self.id}_"
        return prefix + self.name.lower()[: _NAME_LENGTH - len(prefix)]


@dataclass(frozen=True)
class Literal:
    value: str
    dtype: ScalarType


@dataclass(frozen=True)
class Reference:
    symbol: Symbol


@dataclass(frozen=True)
class ArrayAccess:
    symbol: Symbol
    indices: tuple[Expr, ...]


# The operators of one operand, as the IR writes them.
UNARY_OPERATORS = frozenset({"+", "-", ".not."})

# The operators of two operands, but for the power: those of numbers, those of
# LOGICAL values, the comparisons, and all of them.
ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/"})
LOGICAL_OPERATORS = frozenset({".and.", ".or.", ".eqv.", ".neqv."})
COMPARISON_OPERATORS = frozenset({"==", "/=", "<", "<=", ">", ">="})
BINARY_OPERATORS = (
    ARITHMETIC_OPERATORS | LOGICAL_OPERATORS | COMPARISON_OPERATORS
)


@dataclass(frozen=True)
class Unary:
    operator: str
    operand: Expr


@dataclass(frozen=True)
class Binary:
    operator: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Size:
    symbol: Symbol
    dimension: int


@dataclass(frozen=True)
class IntrinsicCall:
    name: str
    arguments: tuple[Expr, ...]
    dtype: ScalarType


Expr = Literal | Reference | ArrayAccess | Unary | Binary | Size | IntrinsicCall


@dataclass(frozen=True)
class Assignment:
    target: Reference | ArrayAccess
    value: Expr
    location: SourceLocation


@dataclass(frozen=True)
class Block:
    statements: tuple[Statement, ...]


@dataclass(frozen=True)
class Loop:
    iterator: Symbol
    lower: Expr
    upper: Expr
    body: Block
    location: SourceLocation
    step: Expr | int = 1

    def list_header_expressions(self) -> tuple[Expr, ...]:
        """
        List the expressions of the DO statement: its bounds, and its step where
        one is written.
        """
        return (self.lower, self.upper) + (
            () if isinstance(self.step, int) else (self.step,)
        )

    def make_step_expression(self) -> Expr:
        """Make an expression of the step, the default 1 included."""
        return (
            Literal(str(self.step), ScalarType.INTEGER)
            if isinstance(self.step, int)
            else self.step
        )


@dataclass(frozen=True)
class If:
    condition: Expr
    then_body: Block
    else_body: Block
    location: SourceLocation


Statement = Assignment | Loop | If


@dataclass(frozen=True)
class FunctionIR:
    name: str
    module: str

    # The dummy arguments of the entry, in the order of its header.
    parameters: tuple[Symbol, ...]

    symbols: tuple[Symbol, ...]
    body: Block
    source: str

    # Lowering can erase short real reductions into ordinary scalar operators.
    # Preserve their host-environment precondition independently of that IR.
    requires_numerical_environment: bool = False


def walk_expr(expression: Expr) -> Iterator[Expr]:
    """Yield expression nodes in source order, including the root."""
    yield expression
    if isinstance(expression, Binary):
        yield from walk_expr(expression.left)
        yield from walk_expr(expression.right)
    elif isinstance(expression, Unary):
        yield from walk_expr(expression.operand)
    elif isinstance(expression, IntrinsicCall):
        for argument in expression.arguments:
            yield from walk_expr(argument)
    elif isinstance(expression, ArrayAccess):
        for index in expression.indices:
            yield from walk_expr(index)


@overload
def substitute_reads(
    expression: ArrayAccess, bindings: Mapping[Symbol, Expr]
) -> ArrayAccess: ...
@overload
def substitute_reads(
    expression: Expr, bindings: Mapping[Symbol, Expr]
) -> Expr: ...
def substitute_reads(expression: Expr, bindings: Mapping[Symbol, Expr]) -> Expr:
    """
    Substitute bound reads once, including those in array indices.

    With ``i`` bound to ``j`` and ``j`` to ``i``, ``a(i,j)`` becomes ``a(j,i)``.
    """
    if isinstance(expression, Reference):
        return bindings.get(expression.symbol, expression)
    if isinstance(expression, Unary):
        return Unary(
            expression.operator, substitute_reads(expression.operand, bindings)
        )
    if isinstance(expression, Binary):
        return Binary(
            expression.operator,
            substitute_reads(expression.left, bindings),
            substitute_reads(expression.right, bindings),
        )
    if isinstance(expression, ArrayAccess):
        return ArrayAccess(
            expression.symbol,
            tuple(
                substitute_reads(index, bindings)
                for index in expression.indices
            ),
        )
    if isinstance(expression, IntrinsicCall):
        return IntrinsicCall(
            expression.name,
            tuple(
                substitute_reads(arg, bindings) for arg in expression.arguments
            ),
            expression.dtype,
        )
    return expression


def list_referenced_symbols(expression: Expr) -> frozenset[Symbol]:
    return frozenset(
        node.symbol
        for node in walk_expr(expression)
        if isinstance(node, (Reference, ArrayAccess, Size))
    )


def walk_statements(block: Block) -> Iterator[Statement]:
    """
    Walk every statement of the block and of the blocks inside it, in source
    order.
    """
    for statement in block.statements:
        yield statement
        if isinstance(statement, If):
            yield from walk_statements(statement.then_body)
            yield from walk_statements(statement.else_body)
        elif isinstance(statement, Loop):
            yield from walk_statements(statement.body)


def list_read_expressions(statement: Statement) -> tuple[Expr, ...]:
    """
    List the expressions that the statement itself reads, not those of its
    blocks.

    They are the value of an assignment and the subscripts of its target, a
    condition, the header of a loop.
    """
    if isinstance(statement, Assignment):
        target = statement.target
        return (
            (statement.value, *target.indices)
            if isinstance(target, ArrayAccess)
            else (statement.value,)
        )

    if isinstance(statement, If):
        return (statement.condition,)
    return statement.list_header_expressions()


def walk_read_expressions(block: Block) -> Iterator[Expr]:
    """
    Walk the expressions that the statements of the block and of the blocks
    inside it read, in source order.
    """
    return (
        expression
        for statement in walk_statements(block)
        for expression in list_read_expressions(statement)
    )


def statement_reads(statement: Statement) -> frozenset[Symbol]:
    return block_reads(Block((statement,)))


def block_reads(block: Block) -> frozenset[Symbol]:
    return frozenset[Symbol]().union(
        *map(list_referenced_symbols, walk_read_expressions(block))
    )


def collect_sized_arrays(block: Block) -> frozenset[Symbol]:
    """
    Collect the arrays of whose extents the statements of a block make a value:
    a loop bound, a count, a condition.
    """
    return frozenset(
        node.symbol
        for expression in walk_read_expressions(block)
        for node in walk_expr(expression)
        if isinstance(node, Size)
    )


def block_writes(block: Block) -> frozenset[Symbol]:
    return frozenset(
        statement.target.symbol
        if isinstance(statement, Assignment)
        else statement.iterator
        for statement in walk_statements(block)
        if not isinstance(statement, If)
    )


def format_expr(
    expression: Expr, name: Callable[[Symbol], str] = attrgetter("cpp_name")
) -> str:
    """
    Format the expression as Fortran-like text.

    Every operation is in parentheses and each symbol is as ``name`` writes
    it, such as ``(fort_v1_a(fort_v2_i) + 1)``.
    """
    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, Reference):
        return name(expression.symbol)
    if isinstance(expression, ArrayAccess):
        return f"{name(expression.symbol)}({', '.join(format_expr(index, name) for index in expression.indices)})"
    if isinstance(expression, Size):
        return f"size({name(expression.symbol)}, {expression.dimension})"
    if isinstance(expression, IntrinsicCall):
        return f"{expression.name}({', '.join(format_expr(argument, name) for argument in expression.arguments)})"
    if isinstance(expression, Unary):
        return f"({expression.operator}{format_expr(expression.operand, name)})"
    return f"({format_expr(expression.left, name)} {expression.operator} {format_expr(expression.right, name)})"


def format_ir(function: FunctionIR) -> str:
    def format_block(value: Block, depth: int) -> Iterator[str]:
        for statement in value.statements:
            prefix = "  " * depth
            if isinstance(statement, Assignment):
                yield f"{prefix}{format_expr(statement.target)} = {format_expr(statement.value)}"
            elif isinstance(statement, If):
                yield f"{prefix}if ({format_expr(statement.condition)}) then"
                yield from format_block(statement.then_body, depth + 1)
                if statement.else_body.statements:
                    yield prefix + "else"
                    yield from format_block(statement.else_body, depth + 1)
                yield prefix + "end if"
            else:
                step = (
                    str(statement.step)
                    if isinstance(statement.step, int)
                    else format_expr(statement.step)
                )
                yield f"{prefix}do {statement.iterator.cpp_name} = {format_expr(statement.lower)}, {format_expr(statement.upper)}, {step}"
                yield from format_block(statement.body, depth + 1)
                yield prefix + "end do"

    return "\n".join(
        [
            f"function {function.module}::{function.name}",
            *format_block(function.body, 1),
        ]
    )
