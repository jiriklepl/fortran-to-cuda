"""Structured dependence queries using only the baseline loop language."""

from dataclasses import replace

import islpy as isl
import pytest

from compiler.analysis import (
    Affine,
    ParallelizationError,
    build_execution_plan,
    dependence,
    format_plan,
    prove_region,
)
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    FileLine,
    FunctionIR,
    If,
    Literal,
    Loop,
    Reference,
    ScalarType,
    SourceLocation,
    Symbol,
)
from compiler.tests.ir_support import narrow

LOCATION = SourceLocation(FileLine("proof_fixture.f90", 12), ())
A = Symbol(0, "a", ScalarType.INTEGER, rank=1, intent="inout", parameter=True)
SOURCE = Symbol(
    1, "source", ScalarType.INTEGER, rank=1, intent="in", parameter=True
)
INDICES = Symbol(
    2, "indices", ScalarType.INTEGER, rank=1, intent="in", parameter=True
)
N = Symbol(3, "n", ScalarType.INTEGER, intent="in", parameter=True)
ITERATOR = Symbol(4, "i", ScalarType.INTEGER)
TEMP = Symbol(5, "temp", ScalarType.INTEGER)
ONE = Literal("1", ScalarType.INTEGER)
POINT = ArrayAccess(A, (Reference(ITERATOR),))
THREE = Literal("3", ScalarType.INTEGER)
HALO_COPY = Assignment(
    ArrayAccess(A, (Binary("+", Reference(N), Reference(ITERATOR)),)),
    POINT,
    LOCATION,
)


def build_function_with_assignment(target, value):
    """
    Build the function whose loop over ``i = 1, n`` runs ``target = value``.
    """
    assignment = Assignment(target, value, LOCATION)
    loop = Loop(ITERATOR, ONE, Reference(N), Block((assignment,)), LOCATION)
    return FunctionIR(
        "entry",
        "proof_case",
        (A, SOURCE, INDICES, N),
        (A, SOURCE, INDICES, N, ITERATOR, TEMP),
        Block((loop,)),
        LOCATION.file_line.path,
    )


def prove_loop(function):
    """
    Prove that the iterations of the loop of ``function`` are independent.

    The proof knows ``n`` as its parameter ``p3``, and no statement follows
    the loop.
    """
    return prove_region(
        0,
        function.body.statements[0],
        {N: Affine(terms=(("p3", 1),))},
        {N},
        Block(()),
    )


@pytest.mark.parametrize("guarded", [False, True])
def test_integer_guard_proves_periodic_halo_copy_only_on_disjoint_domain(
    guarded,
):
    body = (
        If(
            Binary(">=", Reference(N), THREE),
            Block((HALO_COPY,)),
            Block(()),
            LOCATION,
        )
        if guarded
        else HALO_COPY
    )
    region = prove_loop(build_halo_copy(body))
    assert not region.report.conservative

    # Without the guard in the source the region is independent only where the
    # copies do not meet, which is then a condition on the value it starts with.
    assert bool(region.assumptions) is not guarded


def test_integer_guard_does_not_hide_conflicts_in_else_arm():
    unsafe = Assignment(
        POINT,
        ArrayAccess(A, (Binary("-", Reference(ITERATOR), ONE),)),
        LOCATION,
    )
    branch = If(
        Binary(">=", Reference(N), THREE),
        Block((HALO_COPY,)),
        Block((unsafe,)),
        LOCATION,
    )
    region = prove_loop(build_halo_copy(branch))

    # The other arm carries a value from iteration to iteration: the region is
    # independent only for values that never reach it.
    assert region.assumptions


def build_halo_copy(*body):
    """Run the given halo-copy statements over i = 1, 3."""
    loop = Loop(ITERATOR, ONE, THREE, Block(body), LOCATION)
    return replace(
        build_function_with_assignment(POINT, ONE), body=Block((loop,))
    )


def test_region_independent_only_under_condition_reports_its_relations_under_it():
    region = prove_loop(build_halo_copy(HALO_COPY))
    assert region.assumptions

    # The copies meet where n is 1 or 2 away from 0: the region runs for no such
    # n, and its report shows none.
    domain = isl.UnionSet.read_from_str(
        isl.DEFAULT_CONTEXT, region.report.domain
    )
    for n, runs in (
        (-2, False),
        (-1, False),
        (1, False),
        (2, False),
        (3, True),
    ):
        where = isl.Set.read_from_str(
            isl.DEFAULT_CONTEXT, f"[p3] -> {{ : p3 = {n} }}"
        )
        assert domain.intersect_params(where).is_empty() is not runs
    for kind in ("raw", "war", "waw"):
        assert isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, getattr(region.report, kind)
        ).is_empty()


def test_scalar_failure_stands_where_condition_would_separate_copies():
    # Without the carried scalar the region is independent under a condition on
    # n, as above.
    carried = Assignment(
        Reference(TEMP), Binary("+", Reference(TEMP), ONE), LOCATION
    )
    with pytest.raises(
        ParallelizationError, match="before its per-iteration definition"
    ) as error:
        prove_loop(build_halo_copy(carried, HALO_COPY))
    assert "conflict" not in error.value.message


@pytest.mark.parametrize(
    "indirect", [False, True], ids=["exact", "conservative"]
)
def test_success_preserves_model_precision_and_existing_entry_points(indirect):
    value = (
        ArrayAccess(SOURCE, (ArrayAccess(INDICES, (Reference(ITERATOR),)),))
        if indirect
        else POINT
    )
    function = build_function_with_assignment(POINT, value)
    region = prove_loop(function)
    plan = build_execution_plan(function)
    assert region == plan.regions[0]
    assert region.report.conservative is indirect
    assert (
        f"dependence model: {'conservative' if indirect else 'exact'}"
        in format_plan(plan)
    )


@pytest.mark.parametrize(
    ("target", "value", "kind", "conservative"),
    [
        (
            POINT,
            ArrayAccess(A, (Binary("-", Reference(ITERATOR), ONE),)),
            "RAW",
            False,
        ),
        (
            POINT,
            ArrayAccess(A, (Binary("+", Reference(ITERATOR), ONE),)),
            "WAR",
            False,
        ),
        (ArrayAccess(A, (ONE,)), ONE, "WAW", False),
        (
            ArrayAccess(A, (ArrayAccess(INDICES, (Reference(ITERATOR),)),)),
            ONE,
            "WAW",
            True,
        ),
    ],
    ids=["exact-raw", "exact-war", "exact-waw", "conservative-waw"],
)
def test_conflicts_return_evidence_and_strict_compilation_still_rejects(
    target, value, kind, conservative
):
    function = build_function_with_assignment(target, value)
    with pytest.raises(ParallelizationError) as proof:
        prove_loop(function)
    failure = proof.value
    assert kind in failure.message
    if not conservative:
        assert "involving a;" in failure.message
    assert failure.location == LOCATION
    assert failure.witness
    assert f"witness {failure.witness}" in failure.message
    assert failure.conservative is conservative
    with pytest.raises(ParallelizationError) as error:
        build_execution_plan(function)
    assert isinstance(error.value, CompilationError)
    assert vars(error.value) == vars(failure)
    assert str(LOCATION) in str(error.value)
    assert failure.message in str(error.value)


@pytest.mark.parametrize(
    "invalid", ["undefined-read", "zero-stride", "iterator-write"]
)
def test_compilation_errors_propagate_instead_of_becoming_proof_results(
    invalid,
):
    target = Reference(ITERATOR) if invalid == "iterator-write" else POINT
    value = Reference(TEMP) if invalid == "undefined-read" else ONE
    function = build_function_with_assignment(target, value)
    if invalid == "zero-stride":
        function = replace(
            function,
            body=Block((replace(function.body.statements[0], step=0),)),
        )
    with pytest.raises(CompilationError) as error:
        prove_loop(function)
    assert not isinstance(error.value, ParallelizationError)


def test_internal_errors_propagate(monkeypatch):
    def fail_region_model(*args, **kwargs):
        raise RuntimeError("proof engine failed")

    monkeypatch.setattr(dependence, "_region_model", fail_region_model)
    with pytest.raises(RuntimeError, match="proof engine failed"):
        prove_loop(build_function_with_assignment(POINT, ONE))


def build_conditional_function(target, *, predicate=None):
    """
    Build the function whose loop assigns 1 to ``target`` under a condition.

    The condition is ``predicate``, or ``i == 1`` when none is given.
    """
    function = build_function_with_assignment(target, ONE)
    loop = narrow(function.body.statements[0], Loop)
    condition = predicate or Binary("==", Reference(ITERATOR), ONE)
    branch = If(condition, loop.body, Block(()), LOCATION)
    return replace(
        function, body=Block((replace(loop, body=Block((branch,))),))
    )


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(
            POINT, id="affine_branch_success_reports_exact_dependence_model"
        ),
        # Only i=1 writes.
        # The exact predicate eliminates the spurious WAW witness.
        pytest.param(
            ArrayAccess(A, (ONE,)),
            id="affine_branch_excludes_conflict_that_cannot_execute",
        ),
    ],
)
def test_affine_branch_proves_exact_dependence_model(target):
    function = build_conditional_function(target)
    assert not prove_loop(function).report.conservative
    assert "dependence model: exact" in format_plan(
        build_execution_plan(function)
    )


def test_branch_predicate_reads_remain_in_conservative_dependence_model():
    predicate = Binary(
        ">", ArrayAccess(A, (Binary("-", Reference(ITERATOR), ONE),)), ONE
    )
    with pytest.raises(ParallelizationError) as proof:
        prove_loop(build_conditional_function(POINT, predicate=predicate))
    assert proof.value.conservative
    assert "RAW possible loop-carried conflict" in proof.value.message
    assert proof.value.witness
