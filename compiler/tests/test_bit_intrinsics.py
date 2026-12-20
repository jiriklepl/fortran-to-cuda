"""
The bit intrinsics and HYPOT: lowered as Fortran has them, and computed as GNU
Fortran's code computes them.
"""

import shutil
import subprocess
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.emission.common.c_family import render_expression
from compiler.frontend import lower_file
from compiler.ir import (
    Assignment,
    CompilationError,
    IntrinsicCall,
    ScalarType,
    walk_expr,
)
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.ir_support import narrow
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    require_fortran,
)
from compiler.tests.source_paths import LANGUAGE

ENTRY = dedent("""\
    module bits
    implicit none
    contains
    subroutine entry(a, r, d, n, m, x, y)
    integer, intent(out) :: a(:)
    real(4), intent(out) :: r(:)
    real(8), intent(out) :: d(:)
    integer, intent(in) :: n, m
    real(4), intent(in) :: x
    real(8), intent(in) :: y
    {statement}
    end subroutine
    end module
    """)


def find_intrinsic_call(tmp_path, statement):
    """
    Find the intrinsic call that the one statement of an entry lowers to.

    For `a(1) = merge(1, 0, btest(n, m))` it is the call of `btest`: a MERGE
    around the call is passed over.
    """
    source = tmp_path / "bits.f90"
    source.write_text(ENTRY.format(statement=statement))
    (assignment,) = lower_file(source, "entry").body.statements
    return next(
        node
        for node in walk_expr(narrow(assignment, Assignment).value)
        if isinstance(node, IntrinsicCall) and node.name not in {"merge"}
    )


@pytest.mark.parametrize(
    ("statement", "name", "dtype"),
    [
        ("a(1) = merge(1, 0, btest(n, m))", "btest", ScalarType.LOGICAL),
        ("a(1) = merge(1, 0, btest(pos=31, i=n))", "btest", ScalarType.LOGICAL),
        ("a(1) = ibset(n, 31)", "ibset", ScalarType.INTEGER),
        ("a(1) = ibclr(n, 0)", "ibclr", ScalarType.INTEGER),
        ("a(1) = iand(n, m)", "iand", ScalarType.INTEGER),
        ("a(1) = ior(n, 12)", "ior", ScalarType.INTEGER),
        ("a(1) = ieor(n, m)", "ieor", ScalarType.INTEGER),
        ("a(1) = not(n)", "not", ScalarType.INTEGER),
        ("a(1) = ishft(n, -32)", "ishft", ScalarType.INTEGER),
        ("a(1) = ishft(n, m)", "ishft", ScalarType.INTEGER),
        ("r(1) = hypot(x, 2 * x)", "hypot", ScalarType.REAL32),
        ("d(1) = hypot(y, y)", "hypot", ScalarType.REAL),
    ],
)
def test_bit_intrinsics_and_hypot_lower_to_calls_of_their_result_type(
    tmp_path, statement, name, dtype
):
    call = find_intrinsic_call(tmp_path, statement)
    assert (call.name, call.dtype) == (name, dtype)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        # Fortran allows a bit of a default INTEGER at the positions 0..31, and
        # a shift by at most 32 places.
        (
            "a(1) = merge(1, 0, btest(n, 32))",
            "BTEST bit position 32 is outside 0..31",
        ),
        ("a(1) = ibset(n, -1)", "IBSET bit position -1 is outside 0..31"),
        ("a(1) = ibclr(n, 16 * 2)", "IBCLR bit position 32 is outside 0..31"),
        ("a(1) = ishft(n, 33)", "ISHFT shift 33 is outside -32..32"),
        ("a(1) = ishft(n, -33)", "ISHFT shift -33 is outside -32..32"),
        # The bits are those of INTEGER values; HYPOT takes REAL values of one
        # kind.
        (
            "a(1) = merge(1, 0, btest(x, 1))",
            "invalid argument types for intrinsic BTEST",
        ),
        ("a(1) = iand(n, x)", "invalid argument types for intrinsic IAND"),
        ("r(1) = hypot(x, y)", "invalid argument types for intrinsic HYPOT"),
        ("r(1) = hypot(n, n)", "invalid argument types for intrinsic HYPOT"),
        # Of the family, these are not supported.
        ("a(1) = ibits(n, 0, 2)", "unsupported intrinsic ibits"),
        ("a(1) = ishftc(n, 2)", "unsupported intrinsic ishftc"),
    ],
)
def test_what_fortran_does_not_allow_or_compiler_does_not_take_is_refused(
    tmp_path, statement, message
):
    source = tmp_path / "bits.f90"
    source.write_text(ENTRY.format(statement=statement))
    with pytest.raises(CompilationError, match=message):
        lower_file(source, "entry")


@pytest.mark.parametrize(
    ("statement", "rendered"),
    [
        (
            "a(1) = merge(1, 0, btest(n, m))",
            "::generated_kernels::numeric::btest(fort_v3_n, fort_v4_m)",
        ),
        (
            "a(1) = not(n)",
            "::generated_kernels::numeric::complement(fort_v3_n)",
        ),
        (
            "a(1) = ishft(n, m)",
            "::generated_kernels::numeric::ishft(fort_v3_n, fort_v4_m)",
        ),
        ("r(1) = hypot(x, x)", "::hypotf(fort_v5_x, fort_v5_x)"),
        ("d(1) = hypot(y, y)", "::hypot(fort_v6_y, fort_v6_y)"),
    ],
)
def test_bits_are_runtime_helpers_and_hypot_is_math_library_s(
    tmp_path, statement, rendered
):
    # HYPOT is the library's hypot, which does not overflow where the squares of
    # the arguments would.
    assert (
        render_expression(find_intrinsic_call(tmp_path, statement)) == rendered
    )


@pytest.mark.native
def test_runtime_bits_are_gnu_fortran_s_also_beyond_allowed_positions(
    tmp_path,
):
    compiler, fortran = shutil.which("g++"), find_fortran_compiler()
    if compiler is None or fortran is None:
        pytest.skip("Native capability unavailable: g++ and gfortran")

    runtime = Path(__file__).resolve().parents[1] / "runtime"
    sources = LANGUAGE / "bit_intrinsics"
    builds = (
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(runtime),
            str(sources / "bits.cpp"),
            "-o",
            "cpp",
        ],
        [fortran, "-O2", str(sources / "bits.f90"), "-o", "f90"],
    )
    for command in builds:
        built = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, timeout=120
        )
        assert built.returncode == 0, built.stdout + built.stderr

    # Positions and shifts within what Fortran allows, and beyond: GNU Fortran's
    # code takes a bit position modulo 32, and a shift of 32 places or more
    # leaves no bit.
    values = (-5, 0, 1, 12, 2147483647, -2147483648)
    places = (0, 1, 5, 31, 32, 33, 40, 64, -1, -5, -31, -32, -33)
    pairs = "".join(
        f"{value} {place}\n" for value in values for place in places
    )
    results = [
        subprocess.run(
            [f"./{name}"],
            cwd=tmp_path,
            input=pairs,
            text=True,
            capture_output=True,
            timeout=30,
        )
        for name in ("cpp", "f90")
    ]
    assert all(result.returncode == 0 for result in results), [
        result.stderr for result in results
    ]
    cpp, f90 = (result.stdout.splitlines() for result in results)
    assert cpp[:-1] == f90[:-1]

    # HYPOT has no overflow where the squares of its arguments would have one.
    hypots = [float(value) for value in cpp[-1].split()]
    assert hypots == [float(value) for value in f90[-1].split()]
    assert hypots == pytest.approx([5e20, 5e300], rel=1e-6)


def test_nests_of_elmm_s_filter_eligibility_become_entries(tmp_path):
    # The nests are Filter3ord's lines that only filter between points of the
    # complete stencil (BTEST of the eligibility) and FilterEligibility's points
    # (IBSET), as at ELMM's revision fb4342d.
    source = LANGUAGE / "bit_intrinsics/filters.f90"
    selection = Selection(
        ("filters::filter3ord", "filters::filtereligibility"),
        inline=("Filter3ord::FilterLine",),
    )
    prepared = prepare(
        ResidentProject((source,), selection),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    entries = [
        (Path(entry) / "shared_entry.cu").read_text()
        for entry in prepared["entries"]
    ]
    assert sum("numeric::btest(" in entry for entry in entries) == 2
    assert sum("numeric::ibset(" in entry for entry in entries) == 1

    # The loop that asks which boundaries are open stays: its LOGICAL arrays are
    # the routine's, which the host reads after it.
    assert [
        (item["procedure"], item["reason"])
        for item in prepared["selection"]["rejected"]
    ] == [
        (
            "filters::filtereligibility",
            "unsupported inline private array type: filters::filtereligibility::open_hi",
        )
    ]
