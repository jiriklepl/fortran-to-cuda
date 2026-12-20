"""
Intrinsic typing and execution compared with native Fortran on each backend.
"""

import shutil
import subprocess
from textwrap import dedent

import pytest

from compiler.analysis import ParallelizationError, build_execution_plan
from compiler.analysis.semantics import check_expression_type
from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission import read_common_header
from compiler.ir import (
    CompilationError,
    FileLine,
    IntrinsicCall,
    Literal,
    ScalarType,
    SourceLocation,
)
from compiler.ir.intrinsics import INTRINSICS
from compiler.tests.frontend_support import lower_language_entry as lower
from compiler.tests.source_paths import LANGUAGE

REQUESTED = {
    "abs",
    "min",
    "max",
    "sqrt",
    "exp",
    "log",
    "log10",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "real",
    "int",
    "nint",
    "floor",
    "ceiling",
    "mod",
    "modulo",
    "sign",
    "dim",
    "dble",
    "kind",
    "size",
    "lbound",
    "ubound",
    "epsilon",
    "tiny",
    "huge",
    "merge",
}

REAL_FUNCTIONS = (
    "abs",
    "sqrt",
    "exp",
    "log",
    "log10",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
)


def test_requested_intrinsics_are_registered():
    assert INTRINSICS.keys() >= REQUESTED


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("erf(1.0_knd)", "unsupported intrinsic"),
        ("exp(1)", "invalid argument types"),
        ("atan2(1.,1.d0)", "invalid argument types"),
        ("real(.true.)", "invalid argument types"),
        ("dble(.true.)", "invalid argument types"),
        ("int(.false.)", "invalid argument types"),
        ("floor(1)", "invalid argument types"),
        ("ceiling(1)", "invalid argument types"),
        ("nint(1)", "invalid argument types"),
        ("mod(1,2.)", "invalid argument types"),
        ("modulo(1.,2.d0)", "invalid argument types"),
        ("sign(1,2.)", "invalid argument types"),
        ("dim(1.,2.d0)", "invalid argument types"),
        ("merge(1,2,1)", "invalid argument types"),
        ("merge(1.,2.d0,.true.)", "invalid argument types"),
        ("real(1,kind=16)", "unsupported REAL result kind"),
        ("int(1.,kind=8)", "unsupported INT result kind"),
        ("nint(1.,kind=8)", "unsupported NINT result kind"),
        ("real(1,kind=n)", "KIND must be a constant INTEGER"),
        ("real(1,kind=4.)", "KIND must be a constant INTEGER"),
        ("epsilon(1)", "invalid argument types"),
        ("tiny(1)", "invalid argument types"),
        ("huge(.true.)", "invalid argument types"),
        pytest.param(
            "size(n)", "SIZE requires an array", id="size(n)-requires an array"
        ),
        ("lbound(a)", "array-valued results are unsupported"),
        ("ubound(a)", "array-valued results are unsupported"),
        ("ubound(a,dim=0)", "outside rank"),
        ("lbound(a,dim=2)", "outside rank"),
        ("size(a,dim=1.)", "dimension must be INTEGER"),
        ("size(a,kind=8)", "only default INTEGER result kind 4"),
        ("sin(a=1.)", "unknown keyword a in call to intrinsic SIN"),
        ("real(1,a=2)", "duplicate argument a in call to intrinsic REAL"),
        ("real(kind=8)", "missing required argument"),
        ("mod(n,0)", "division by zero"),
        ("modulo(1,0)", "division by zero"),
        ("sign((-2147483647-1),1)", "constant expression overflows"),
        ("dim(2147483647,-1)", "constant expression overflows"),
    ],
)
def test_invalid_intrinsics_are_rejected(tmp_path, call, message):
    statement = "a(1)=" + call
    with pytest.raises(CompilationError, match=message) as failure:
        prepare_function(lower(tmp_path, statement), options=CompilerOptions())

    path = tmp_path / "language.f90"
    assert failure.value.location is not None
    lines = path.read_text().splitlines()
    assert failure.value.location.file_line == FileLine(
        str(path), lines.index(statement) + 1
    )


def test_merge_missing_argument_reports_syntax_error(tmp_path):
    statement = "a(1)=merge(1,mask=.true.)"
    with pytest.raises(CompilationError, match="expects 3 arg") as failure:
        prepare_function(lower(tmp_path, statement), options=CompilerOptions())

    path = tmp_path / "language.f90"
    assert failure.value.location is not None
    assert failure.value.location.file_line == FileLine(str(path), 1)
    line = path.read_text().splitlines().index(statement) + 1
    assert f"invalid Fortran syntax: at line {line}\n>>>{statement}" in str(
        failure.value
    )


def test_ir_validation_checks_conversion_kind_and_result_type():
    location = SourceLocation(FileLine("intrinsics.f90", 10), ())
    args = (Literal("1", ScalarType.INTEGER), Literal("8", ScalarType.INTEGER))
    assert (
        check_expression_type(
            IntrinsicCall("real", args, ScalarType.REAL), location
        )
        is ScalarType.REAL
    )
    with pytest.raises(CompilationError, match="result type does not match"):
        check_expression_type(
            IntrinsicCall("real", args, ScalarType.REAL32), location
        )
    with pytest.raises(CompilationError, match="unsupported INT result kind"):
        check_expression_type(
            IntrinsicCall("int", args, ScalarType.INTEGER), location
        )


def test_merge_sources_still_participate_in_dependence_and_definition_checks(
    tmp_path,
):
    function = lower(
        tmp_path,
        dedent("""\
            do i=2,n
            a(i)=merge(a(i-1),a(i),i>2)
            enddo"""),
    )
    with pytest.raises(ParallelizationError, match="RAW"):
        build_execution_plan(function)
    function = lower(tmp_path, "a(1)=merge(t,1.d0,n>0)", "real(8)::t")
    with pytest.raises(CompilationError, match="read before definition"):
        build_execution_plan(function)


@pytest.mark.native
def test_integer_remainder_boundary_and_argument_evaluation(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("native C++ compiler is unavailable")
    (tmp_path / "common_functions.cuh").write_text(read_common_header())

    for command in (
        [
            compiler,
            "-std=c++17",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=undefined",
            "-I",
            str(tmp_path),
            str(LANGUAGE / "intrinsics.cpp"),
            "-o",
            "numeric",
        ],
        [str(tmp_path / "numeric")],
    ):
        result = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
