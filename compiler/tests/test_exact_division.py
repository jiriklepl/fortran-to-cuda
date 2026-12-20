"""
Exact power-of-two division keeps scalar types and exceptional bit patterns.
"""

import os
import shutil
import subprocess

import pytest

from compiler.emission import read_common_header
from compiler.emission.common.c_family import render_expression
from compiler.emission.numerical_contract import list_cuda_compile_options
from compiler.ir import Binary, Literal, Reference, ScalarType, Symbol
from compiler.tests.source_paths import LANGUAGE


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (ScalarType.REAL, ScalarType.REAL),
        (ScalarType.REAL32, ScalarType.REAL32),
        (ScalarType.INTEGER, ScalarType.REAL),
        (ScalarType.REAL, ScalarType.INTEGER),
        (ScalarType.REAL32, ScalarType.REAL),
        (ScalarType.REAL, ScalarType.REAL32),
    ],
)
def test_dynamic_floating_division_preserves_operand_types(left, right):
    a, b = Symbol(0, "a", left), Symbol(1, "b", right)
    assert render_expression(Binary("/", Reference(a), Reference(b))) == (
        "::generated_kernels::numeric::divide(fort_v0_a, fort_v1_b)"
    )


def test_integer_division_and_constant_floating_divisors_retain_original_lowering():
    a, b = (
        Symbol(0, "a", ScalarType.INTEGER),
        Symbol(1, "b", ScalarType.INTEGER),
    )
    assert (
        render_expression(Binary("/", Reference(a), Reference(b)))
        == "(fort_v0_a / fort_v1_b)"
    )
    x = Symbol(2, "x", ScalarType.REAL)
    assert (
        render_expression(
            Binary("/", Reference(x), Literal("3.", ScalarType.REAL))
        )
        == "(fort_v2_x / 3.)"
    )


@pytest.mark.cuda
def test_cuda_exact_division_matches_original_bits_across_exponents_and_special_values(
    tmp_path,
):
    nvcc, host = (
        shutil.which("nvcc"),
        shutil.which("g++-14") or shutil.which("g++"),
    )
    if not nvcc or not host:
        pytest.skip("CUDA and C++ compiler required")
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get(
        "NVCC_APPEND_FLAGS"
    ):
        pytest.skip(
            "NVCC options from the environment would change what is compiled"
        )
    (tmp_path / "runtime.hpp").write_text(read_common_header())
    source = LANGUAGE / "exact_division.cu"
    command = [
        nvcc,
        "-ccbin",
        host,
        "-std=c++17",
        "-O3",
        "-Xcompiler=-fopenmp",
        "-arch=" + os.environ.get("FORT_TEST_CUDA_ARCH", "native"),
        "-I",
        str(tmp_path),
        *list_cuda_compile_options(),
        str(source),
        "-o",
        str(tmp_path / "division"),
    ]
    build = subprocess.run(command, text=True, capture_output=True, timeout=120)
    (tmp_path / "compile.log").write_text(build.stdout + build.stderr)
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run(
        [str(tmp_path / "division")], text=True, capture_output=True, timeout=60
    )
    (tmp_path / "result.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == ["PASS 4 32768", "PASS 8 147456"]
