"""
The default INTEGER ABI has checked constants and unchanged runtime arithmetic.
"""

import shutil
import subprocess
from textwrap import dedent

import pytest

from compiler.addressing.ranges import prove_range
from compiler.analysis import build_execution_plan
from compiler.analysis.dependence import Affine, convert_to_affine
from compiler.analysis.semantics import (
    evaluate_integer as evaluate_integer_in_semantics,
)
from compiler.driver.options import CompilerOptions
from compiler.emission.common.c_family import render_expression
from compiler.frontend import lower_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    FileLine,
    FunctionIR,
    IntegerRange,
    IntrinsicCall,
    Literal,
    Reference,
    ScalarType,
    SourceLocation,
    Symbol,
    Unary,
)
from compiler.ir.integers import (
    INTEGER_MAX,
    INTEGER_MIN,
    evaluate_integer,
    truncate_quotient,
)

INTEGER = ScalarType.INTEGER
LOCATION = SourceLocation(FileLine("integer_case.f90", 17), ())
N = Symbol(0, "n", INTEGER, intent="in", parameter=True)
T = Symbol(1, "t", INTEGER)
A = Symbol(2, "a", INTEGER, intent="inout", rank=1, parameter=True)


def make_literal(value):
    return Literal(str(value), INTEGER)


def write_source(tmp_path, body):
    path = tmp_path / "integers.f90"
    path.write_text(
        dedent("""\
            ! kernels
            module integer_case
            contains
            ! kernel
            subroutine entry(a,n)
            integer,intent(inout)::a(:)
            integer,intent(in)::n
            integer::i,t
            """)
        + body
        + "\nend subroutine\nend module\n"
    )
    return path


def build_function(expression):
    """Build the IR of an entry whose one statement is `t = expression`."""
    return FunctionIR(
        "entry",
        "integer_case",
        (A, N),
        (A, N, T),
        Block((Assignment(Reference(T), expression, LOCATION),)),
        LOCATION.file_line.path,
    )


@pytest.mark.parametrize(
    "token",
    [
        "2147483648",
        "-2147483648",
        "+2147483648",
        "-2147483649",
        "99999999999999999999",
    ],
)
@pytest.mark.parametrize(
    "context",
    [
        "a(1)={}",
        "a({})=1",
        dedent("""\
            do i=1,{}
            a(1)=1
            enddo"""),
        "a(1)=min(n,{})",
    ],
)
def test_source_literal_tokens_must_fit_before_unary_signs(
    tmp_path, token, context
):
    path = write_source(tmp_path, context.format(token))
    with pytest.raises(
        CompilationError, match="default INTEGER literal is out of range"
    ) as error:
        lower_file(path, "entry")
    assert error.value.location == SourceLocation(FileLine(str(path), 9), ())


@pytest.mark.parametrize(
    "expression",
    [
        "2147483647+1",
        "(-2147483647-1)-1",
        "2147483647*2",
        "-(-2147483647-1)",
        "(-2147483647-1)/(-1)",
        "abs(-2147483647-1)",
        "(2147483647+1)-1",
        "min(n,2147483647+1)",
        "max(n,abs(-2147483647-1))",
        "n+(2147483647*2)",
        "min(0,2147483647+1)",
        "1/0",
        "n/0",
        "max(n,1/0)",
        "n+(1/(2-2))",
    ],
)
def test_invalid_constant_subexpressions_are_rejected(tmp_path, expression):
    path = write_source(tmp_path, "a(1)=" + expression)
    with pytest.raises(
        CompilationError,
        match="default INTEGER (constant expression overflows|division by zero)",
    ) as error:
        build_execution_plan(
            lower_file(path, "entry"), options=CompilerOptions()
        )
    assert error.value.location == SourceLocation(FileLine(str(path), 9), ())


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (make_literal(INTEGER_MIN), INTEGER_MIN),
        (make_literal(INTEGER_MAX), INTEGER_MAX),
        (make_literal("0008"), 8),
        (
            Binary("-", Unary("-", make_literal(INTEGER_MAX)), make_literal(1)),
            INTEGER_MIN,
        ),
        (Binary("/", make_literal(-7), make_literal(3)), -2),
        (Binary("/", make_literal(7), make_literal(-3)), -2),
        (Binary("/", make_literal(-7), make_literal(-3)), 2),
        (Binary("/", make_literal(INTEGER_MIN), make_literal(1)), INTEGER_MIN),
        (
            IntrinsicCall(
                "min",
                (
                    make_literal(INTEGER_MAX),
                    make_literal(INTEGER_MIN),
                    make_literal(0),
                ),
                INTEGER,
            ),
            INTEGER_MIN,
        ),
        (
            IntrinsicCall(
                "max",
                (
                    make_literal(INTEGER_MIN),
                    make_literal(0),
                    make_literal(INTEGER_MAX),
                ),
                INTEGER,
            ),
            INTEGER_MAX,
        ),
        (
            IntrinsicCall("abs", (make_literal(-INTEGER_MAX),), INTEGER),
            INTEGER_MAX,
        ),
        (Reference(N), None),
        (Binary("/", Reference(N), make_literal(-1)), None),
        (
            IntrinsicCall(
                "min", (Reference(N), make_literal(INTEGER_MIN)), INTEGER
            ),
            None,
        ),
        (Binary("/", Literal("1.0", ScalarType.REAL32), make_literal(0)), None),
    ],
)
def test_checked_evaluation_keeps_valid_values_and_unknown_runtime_values(
    expression, expected
):
    assert evaluate_integer(expression) == expected
    assert evaluate_integer_in_semantics(expression) == expected
    build_execution_plan(build_function(expression))


@pytest.mark.parametrize(
    ("left", "right", "quotient"),
    [
        (7, 2, 3),
        (-7, 2, -3),
        (7, -2, -3),
        (-7, -2, 3),
        (0, -5, 0),
        (INTEGER_MIN, 1, INTEGER_MIN),
    ],
)
def test_constant_integer_division_truncates_toward_zero_in_every_stage(
    left, right, quotient
):
    expression = Binary("/", make_literal(left), make_literal(right))
    assert truncate_quotient(left, right) == quotient
    assert evaluate_integer(expression) == quotient
    assert convert_to_affine(expression, {}, {}) == Affine(quotient)
    assert prove_range(expression, {}).interval == IntegerRange(
        quotient, quotient
    )


@pytest.mark.parametrize(
    "expression",
    [
        make_literal(INTEGER_MAX + 1),
        make_literal(INTEGER_MIN - 1),
        Unary("-", make_literal(INTEGER_MIN)),
        Binary("*", make_literal(INTEGER_MAX), make_literal(2)),
        Binary("/", make_literal(INTEGER_MIN), make_literal(-1)),
        Binary("/", Reference(N), make_literal(0)),
        IntrinsicCall("abs", (make_literal(INTEGER_MIN),), INTEGER),
        IntrinsicCall(
            "min",
            (
                Reference(N),
                Binary("+", make_literal(INTEGER_MAX), make_literal(1)),
            ),
            INTEGER,
        ),
        Binary(
            "+", Reference(N), Binary("/", make_literal(1), make_literal(0))
        ),
        Binary(
            "+",
            Literal("1.0", ScalarType.REAL32),
            Binary("+", make_literal(INTEGER_MAX), make_literal(1)),
        ),
        ArrayAccess(
            A, (Binary("+", Reference(N), make_literal(INTEGER_MAX + 1)),)
        ),
    ],
)
def test_manually_constructed_ir_has_identical_integer_validation(expression):
    with pytest.raises(CompilationError, match="default INTEGER") as error:
        build_execution_plan(
            build_function(expression), options=CompilerOptions()
        )
    assert error.value.location == LOCATION


@pytest.mark.native
def test_manually_constructed_int_min_has_cpp_int_type(tmp_path):
    executable = shutil.which("g++")
    if executable is None:
        pytest.skip("C++ compiler is unavailable")
    rendered = render_expression(make_literal(INTEGER_MIN))
    path = tmp_path / "minimum.cpp"
    path.write_text(f"""\
#include <type_traits>
#include <limits>
static_assert(std::is_same_v<decltype({rendered}), int>);
static_assert({rendered} == std::numeric_limits<int>::min());
""")
    result = subprocess.run(
        [
            executable,
            "-std=c++17",
            "-c",
            str(path),
            "-o",
            str(tmp_path / "minimum.o"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


BOUNDARY_BODY = """a(1)=2147483647
a(2)=(-2147483647-1)
a(3)=abs(-2147483647)
a(4)=min(2147483647,(-2147483647-1),n)
a(5)=max((-2147483647-1),n,2147483647)
a(6)=(-7)/3
a(7)=7/(-3)
a(8)=(-7)/(-3)
a(9)=(-2147483647-1)/1
a(10)=0008
do i=2147483646,2147483644,-1
 a(2147483647-i+10)=i
enddo
do i=(-2147483647-1),(-2147483646)
 a(i+2147483647+15)=i
enddo
do i=1,0
 a(1)=0
enddo"""
