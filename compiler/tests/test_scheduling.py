"""
Check schedule selection and execute emitted coordinate maps without a GPU.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from compiler.driver.options import CompilerOptions
from compiler.emission.common.resources import read_common_header
from compiler.emission.common.schedules import write_checked_product
from compiler.emission.cuda.kernels import generate_kernel, generate_launch
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    ConditionalRegion,
    ExecutionPlan,
    Expr,
    FileLine,
    FunctionIR,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    RegionReport,
    RegionSchedule,
    ScalarType,
    SourceLocation,
    Symbol,
)
from compiler.scheduling import schedule_plan
from compiler.tests.ir_support import narrow

LOCATION = SourceLocation(FileLine("schedules.f90", 8), ())


def _make_integer(value: int) -> Literal:
    return Literal(str(value), ScalarType.INTEGER)


def _build_example(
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
    value = _make_integer(0)
    for axis, iterator in enumerate(iterators):
        value = Binary(
            "+",
            value,
            Binary("*", _make_integer(10**axis), Reference(iterator)),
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
            _make_integer(lower),
            _make_integer(upper),
            body,
            LOCATION,
            stride,
        )
        loops.insert(0, loop)
        body = Block((loop,))
    function = FunctionIR(
        "example",
        "test_schedule",
        (array,),
        (array, *iterators),
        body,
        "schedules.f90",
    )
    region = ParallelRegion(
        0,
        tuple(loops),
        (assignment,),
        (),
        (array,),
        RegionReport("", "", "", "", "", "", ""),
        Block((assignment,)),
    )
    return function, ExecutionPlan((region,))


def _write_launch(region: ParallelRegion) -> list[str]:
    return generate_launch(
        region,
        stream="stream",
        error_check="check();",
        launch_record="record();",
    )


def _read_axis_order(region: ParallelRegion) -> tuple[int, ...]:
    """Read the axis order of a scheduled region."""
    return narrow(region.schedule, RegionSchedule).axis_order


def _schedule_example(
    rank: int = 2, **kwargs
) -> tuple[FunctionIR, ExecutionPlan]:
    function, plan = _build_example(rank)
    return function, schedule_plan(plan, options=CompilerOptions(**kwargs))


def test_auto_schedule_favors_fortran_contiguity_and_source_option_preserves_order() -> (
    None
):
    _, auto = _schedule_example()
    _, source = _schedule_example(schedule="source")
    _, level_zero = _schedule_example(opt_level=0)
    _, explicit_auto = _schedule_example(opt_level=0, schedule="auto")
    assert _read_axis_order(auto.regions[0]) == (0, 1)
    assert _read_axis_order(source.regions[0]) == (1, 0)
    assert level_zero.regions[0].schedule == source.regions[0].schedule
    assert explicit_auto.regions[0].schedule == auto.regions[0].schedule
    assert auto.regions[0].loops == source.regions[0].loops
    assert "fastest-first [i0,i1]" in auto.reports[0]


def test_unscheduled_plan_api_keeps_source_order() -> None:
    _, plan = _build_example()
    scheduled = schedule_plan(plan, options=CompilerOptions(schedule="source"))

    # The shared package records explicit plan provenance.
    # Compare the actual coordinate mapping and launch policy, independently of
    # that metadata.
    assert generate_kernel(plan.regions[0]) == generate_kernel(
        scheduled.regions[0]
    )
    assert _write_launch(plan.regions[0]) == _write_launch(scheduled.regions[0])


def test_writes_have_twice_locality_weight_of_reads() -> None:
    _, plan = _build_example()
    region = plan.regions[0]
    assignment = region.assignments[0]
    target = narrow(assignment.target, ArrayAccess)
    transposed = ArrayAccess(target.symbol, tuple(reversed(target.indices)))
    assignment = replace(assignment, value=transposed)
    region = replace(
        region, assignments=(assignment,), body=Block((assignment,))
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert _read_axis_order(scheduled.regions[0]) == (0, 1)
    assert "((2, 1), (1, 2))" in scheduled.reports[0]


def test_locality_uses_constant_factors_and_signed_unit_divisors() -> None:
    _, plan = _build_example()
    region = plan.regions[0]
    assignment = region.assignments[0]
    target = narrow(assignment.target, ArrayAccess)
    i, j = target.indices

    def schedule(first: Expr, second: Expr) -> ExecutionPlan:
        access = replace(target, indices=(first, second))
        write = replace(assignment, target=access)
        example = replace(region, assignments=(write,), body=Block((write,)))
        return schedule_plan(
            ExecutionPlan((example,)), options=CompilerOptions()
        )

    for sign in (1, -1):
        unit = _make_integer(sign)
        quotient = Binary("/", i, unit)
        difference = Binary("-", quotient, Binary("*", unit, i))
        scheduled = schedule(quotient, difference)
        assert "locality scores=((2, 0), (0, 0))" in scheduled.reports[0]

    for factor in (Binary("-", j, j), Binary("-", i, i)):
        scheduled = schedule(i, Binary("*", i, factor))
        assert "locality scores=((0, 0), (0, 0))" in scheduled.reports[0]
        assert _read_axis_order(scheduled.regions[0]) == (1, 0)


def test_unknown_accesses_and_runtime_strides_receive_no_locality_credit() -> (
    None
):
    _, plan = _build_example()
    region = plan.regions[0]
    assignment = region.assignments[0]
    i, j = narrow(assignment.target, ArrayAccess).indices
    indirect = replace(assignment.target, indices=(Binary("*", i, i), j))
    assignment = replace(assignment, target=indirect)
    region = replace(
        region, assignments=(assignment,), body=Block((assignment,))
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert _read_axis_order(scheduled.regions[0]) == (1, 0)
    stride = Symbol(99, "stride", ScalarType.INTEGER, parameter=True)
    region = replace(
        plan.regions[0],
        loops=tuple(
            replace(loop, step=Reference(stride)) for loop in region.loops
        ),
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert _read_axis_order(scheduled.regions[0]) == (1, 0)


def test_loop_along_which_iteration_reaches_furthest_follows_fastest_one() -> (
    None
):
    _, plan = _build_example(3)
    region = plan.regions[0]
    array = region.assignments[0].target.symbol
    first, second, third = (Reference(loop.iterator) for loop in region.loops)
    other = Symbol(50, "b", ScalarType.INTEGER, 3, "in", True)
    lower = Symbol(51, "lb", ScalarType.INTEGER)

    def build_region(*values: ArrayAccess) -> ParallelRegion:
        value = values[0]
        for more in values[1:]:
            value = Binary("+", value, more)
        assignment = replace(region.assignments[0], value=value)
        return replace(
            region, assignments=(assignment,), body=Block((assignment,))
        )

    def order(changed: ParallelRegion) -> tuple[int, ...]:
        return _read_axis_order(
            schedule_plan(
                ExecutionPlan((changed,)), options=CompilerOptions()
            ).regions[0]
        )

    def shift(index: Reference, by: int) -> Binary:
        # A subscript as an entry has it: counted from the lower bound that the
        # array was bound with.
        return Binary(
            "+",
            Binary(
                "-", Binary("+", index, _make_integer(by)), Reference(lower)
            ),
            _make_integer(1),
        )

    # Elements three to either side along the last loop: that loop comes right
    # after the fastest one.
    reaching = build_region(
        ArrayAccess(other, (first, second, shift(third, -3))),
        ArrayAccess(other, (first, second, shift(third, 3))),
    )
    assert order(region) == (0, 1, 2)
    assert order(reaching) == (0, 2, 1)
    assert (
        "reaches=(0, 0, 6)"
        in schedule_plan(
            ExecutionPlan((reaching,)), options=CompilerOptions()
        ).reports[0]
    )

    # A loop inside the iteration that reads them one after another reaches as
    # far.
    counter = Symbol(52, "kk", ScalarType.INTEGER)
    summed = Assignment(
        region.assignments[0].target,
        ArrayAccess(other, (first, second, Reference(counter))),
        LOCATION,
    )
    inner = Loop(
        counter,
        Binary("-", third, _make_integer(3)),
        Binary("+", third, _make_integer(3)),
        Block((summed,)),
        LOCATION,
    )
    looped = replace(region, body=Block((inner,)))
    assert order(looped) == (0, 2, 1)

    # A loop along which an iteration reaches no further than a compact stencil
    # keeps the order of the dimensions, and so do loops that reach equally far.
    assert order(
        build_region(
            ArrayAccess(other, (first, second, shift(third, -2))),
            ArrayAccess(other, (first, second, shift(third, 2))),
        )
    ) == (0, 1, 2)
    assert order(
        build_region(
            ArrayAccess(other, (first, shift(second, -3), shift(third, -3))),
            ArrayAccess(other, (first, shift(second, 3), shift(third, 3))),
        )
    ) == (0, 1, 2)
    assert order(
        build_region(
            ArrayAccess(other, (shift(first, -4), second, third)),
            ArrayAccess(other, (shift(first, 4), second, third)),
        )
    ) == (0, 1, 2)
    assert order(build_region(ArrayAccess(array, (first, second, third)))) == (
        0,
        1,
        2,
    )


def test_schedule_handles_conditional_branches_and_mixed_ranks() -> None:
    _, plan = _build_example(3)
    _, branch = _build_example(1)
    conditional = ConditionalRegion(
        _make_integer(1), branch, ExecutionPlan(()), LOCATION
    )
    nested = ExecutionPlan((*plan.steps, conditional))
    scheduled = schedule_plan(nested, options=CompilerOptions())
    assert len(scheduled.regions) == 2
    assert _read_axis_order(scheduled.regions[1]) == (0,)


def test_cuda_launch_is_bounded_and_products_are_checked() -> None:
    _, plan = _schedule_example()
    launch = "\n".join(_write_launch(plan.regions[0]))
    kernel = "\n".join(generate_kernel(plan.regions[0]))
    assert "fort_internal_needed_blocks > 65535 ? 65535" in launch
    assert "overflows size_t" in "\n".join(
        write_checked_product("fort_internal_total", ("extent0", "extent1"))
    )
    assert "while (fort_internal_" in kernel
    assert "gridDim.x" in kernel


def _compile_shared(
    tmp_path: Path, source: str, *, openmp: bool = False
) -> ctypes.CDLL:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Native capability unavailable: g++ is not installed")
    (tmp_path / "support.cuh").write_text(read_common_header())
    (tmp_path / "test.cpp").write_text(source)
    library = tmp_path / "test.so"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-shared",
            "-fPIC",
            *("-fopenmp",) * openmp,
            "test.cpp",
            "-o",
            str(library),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    return ctypes.CDLL(str(library))


def test_constant_integer_division_stride_receives_locality_credit() -> None:
    _, plan = _build_example()
    region = plan.regions[0]
    region = replace(
        region,
        loops=tuple(
            replace(loop, step=Binary("/", _make_integer(4), _make_integer(4)))
            for loop in region.loops
        ),
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert _read_axis_order(scheduled.regions[0]) == (0, 1)
    assert "((2, 0), (0, 2))" in scheduled.reports[0]
