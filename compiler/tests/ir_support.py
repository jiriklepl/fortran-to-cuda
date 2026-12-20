"""Construct and interpret small examples of compiler IR in tests."""

from collections.abc import Callable
from operator import attrgetter

from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    ExecutionPlan,
    FileLine,
    FunctionIR,
    IntrinsicCall,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    RegionReport,
    ScalarType,
    Size,
    SourceLocation,
    Symbol,
    Unary,
)
from compiler.ir.integers import INTEGER_MAX, INTEGER_MIN

EMPTY_REPORT = RegionReport("", "", "", "", "", "", "")
LOCATION = SourceLocation(FileLine("schedules.f90", 8), ())


def narrow[T](value: object, kind: type[T]) -> T:
    """
    Return `value` as an instance of `kind`, and fail the test when it is not.

    For a body whose first statement is a loop:

    loop = narrow(function.body.statements[0], Loop)
    """
    assert isinstance(value, kind), (
        f"expected {kind.__name__}, got {type(value).__name__}"
    )
    return value


def make_integer(value: int | str) -> Literal:
    return Literal(str(value), ScalarType.INTEGER)


def make_function(
    body, symbols, arguments, *, name="kernel", module="kernel_module"
) -> FunctionIR:
    """Make a function from statements with a common source file."""
    return FunctionIR(
        name,
        module,
        tuple(arguments),
        tuple(symbols),
        Block(tuple(body)),
        body[0].location.file_line.path,
    )


def lower_name(symbol: Symbol) -> str:
    return symbol.name.lower()


def evaluate(
    expression,
    scalars,
    *,
    key: Callable[[Symbol], str | Symbol] = attrgetter("name"),
    extents=None,
    arrays=None,
    checked=False,
):
    """Interpret source arithmetic independently of the compiler.

    The range oracle keys values by symbol and checks every intermediate.
    Footprints use lowercase names.
    Schedules use exact names by default.
    """

    def visit(node):
        if isinstance(node, Literal):
            result = (
                int(node.value)
                if node.dtype == ScalarType.INTEGER
                else float(node.value)
            )
        elif isinstance(node, Reference):
            result = scalars[key(node.symbol)]
        elif isinstance(node, Size):
            assert extents is not None
            result = extents[key(node.symbol)][node.dimension - 1]
        elif isinstance(node, ArrayAccess):
            assert arrays is not None
            coordinates = tuple(visit(index) for index in node.indices)
            result = arrays[key(node.symbol)][coordinates]
        elif isinstance(node, Unary):
            value = visit(node.operand)
            result = -value if node.operator == "-" else value
        elif isinstance(node, IntrinsicCall):
            values = [visit(argument) for argument in node.arguments]
            result = {"abs": abs, "min": min, "max": max}[node.name](*values)
        else:
            assert isinstance(node, Binary)
            left, right = visit(node.left), visit(node.right)
            if node.operator == "+":
                result = left + right
            elif node.operator == "-":
                result = left - right
            elif node.operator == "*":
                result = left * right
            else:
                assert node.operator == "/"
                if right == 0:
                    raise ArithmeticError("zero divisor")
                if isinstance(left, int) and isinstance(right, int):
                    quotient = abs(left) // abs(right)
                    result = (
                        quotient if (left >= 0) == (right >= 0) else -quotient
                    )
                else:
                    result = left / right
        if checked and not INTEGER_MIN <= result <= INTEGER_MAX:
            raise ArithmeticError("integer overflow")
        return result

    return visit(expression)


def build_example(
    rank: int = 2, bounds: tuple[tuple[int, int, int], ...] | None = None
) -> tuple[FunctionIR, ExecutionPlan]:
    """
    Build a function of one nest of `rank` loops, and its plan of one region.

    `bounds` holds the lower bound, the upper bound and the step of each
    loop, the outermost first; by default each loop runs from 1 to 3.
    For rank 2 the nest is:

        do i0 = 1, 3
            do i1 = 1, 3
                a(i0, i1) = 0 + 1 * i0 + 10 * i1
            end do
        end do
    """
    array = Symbol(0, "a", ScalarType.INTEGER, rank, "inout", True)
    iterators = tuple(
        Symbol(axis + 1, f"i{axis}", ScalarType.INTEGER) for axis in range(rank)
    )
    value = make_integer(0)
    for axis, iterator in enumerate(iterators):
        value = Binary(
            "+",
            value,
            Binary("*", make_integer(10**axis), Reference(iterator)),
        )
    assignment = Assignment(
        ArrayAccess(
            array, tuple(Reference(iterator) for iterator in iterators)
        ),
        value,
        LOCATION,
    )
    body = Block((assignment,))
    loops = []
    bounds = bounds or tuple((1, 3, 1) for _ in iterators)
    for iterator, (lower, upper, stride) in reversed(
        tuple(zip(iterators, bounds, strict=True))
    ):
        loop = Loop(
            iterator,
            make_integer(lower),
            make_integer(upper),
            body,
            LOCATION,
            stride,
        )
        loops.insert(0, loop)
        body = Block((loop,))
    function = make_function(
        body.statements,
        (array, *iterators),
        (array,),
        name="example",
        module="test_schedule",
    )
    region = ParallelRegion(
        0,
        tuple(loops),
        (assignment,),
        (),
        (array,),
        EMPTY_REPORT,
        Block((assignment,)),
    )
    return function, ExecutionPlan((region,))
