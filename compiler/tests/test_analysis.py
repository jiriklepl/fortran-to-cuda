"""
Dependence mathematics and scalar lifetime checks, independent of emission.
"""

from itertools import product
from textwrap import dedent
from typing import NamedTuple

import islpy as isl
import pytest

from compiler.analysis import (
    ParallelizationError,
    build_execution_plan,
    find_ordered_conflicts,
)
from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.frontend import lower_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    FileLine,
    FunctionIR,
    Literal,
    Loop,
    Reference,
    ScalarType,
    SourceLocation,
    Symbol,
)
from compiler.tests.ir_support import narrow

LOCATION = SourceLocation(FileLine("analysis_fixture.f90", 12), ())


def make_integer(value):
    return Literal(str(value), ScalarType.INTEGER)


def make_function(body, symbols, dummy_arguments):
    return FunctionIR(
        "kernel",
        "kernel_module",
        tuple(dummy_arguments),
        tuple(symbols),
        Block(tuple(body)),
        LOCATION.file_line.path,
    )


def make_one_loop_function(assignments, *, after=(), before=(), upper=None):
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    temp = Symbol(3, "temp", ScalarType.REAL)
    body = assignments(arr, i, temp)
    loop = Loop(
        i, make_integer(1), upper or Reference(n), Block(tuple(body)), LOCATION
    )
    return make_function((*before, loop, *after), (arr, n, i, temp), (arr, n))


@pytest.mark.parametrize(("offset", "kind"), [(-1, "RAW"), (1, "WAR")])
def test_neighbor_recurrences_report_relation_and_witness(offset, kind):
    def make_body(arr, i, temp):
        return [
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                ArrayAccess(
                    arr, (Binary("+", Reference(i), make_integer(offset)),)
                ),
                LOCATION,
            )
        ]

    with pytest.raises(CompilationError, match=kind) as error:
        build_execution_plan(make_one_loop_function(make_body))

    assert "witness" in str(error.value)
    assert "analysis_fixture.f90:12" in str(error.value)
    assert "arr" in str(error.value)


def test_constant_element_writes_are_not_parallel():
    with pytest.raises(CompilationError, match="WAW"):
        build_execution_plan(
            make_one_loop_function(
                lambda arr, i, temp: [
                    Assignment(
                        ArrayAccess(arr, (make_integer(1),)),
                        make_integer(0),
                        LOCATION,
                    )
                ]
            )
        )


def test_same_iteration_order_and_private_temporaries_are_allowed():
    def make_body(arr, i, temp):
        return [
            Assignment(
                Reference(temp), ArrayAccess(arr, (Reference(i),)), LOCATION
            ),
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                Binary("*", Reference(temp), make_integer(2)),
                LOCATION,
            ),
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                ArrayAccess(arr, (Reference(i),)),
                LOCATION,
            ),
        ]

    region = build_execution_plan(make_one_loop_function(make_body)).regions[0]
    assert [symbol.name for symbol in region.private_symbols] == ["temp"]
    assert "S1" in region.report.raw
    assert "S2" in region.report.raw


def test_scalar_reduction_is_not_privatized():
    def make_body(arr, i, temp):
        return [
            Assignment(
                Reference(temp),
                Binary("+", Reference(temp), ArrayAccess(arr, (Reference(i),))),
                LOCATION,
            )
        ]

    with pytest.raises(
        CompilationError, match="read before its per-iteration definition"
    ):
        build_execution_plan(make_one_loop_function(make_body))


def test_scalar_liveout_and_final_induction_value_are_rejected():
    for symbol in (
        Symbol(3, "temp", ScalarType.REAL),
        Symbol(2, "i", ScalarType.INTEGER),
    ):
        after = Assignment(
            Reference(Symbol(4, "result", ScalarType.REAL)),
            Reference(symbol),
            LOCATION,
        )
        with pytest.raises(CompilationError, match="live after"):
            build_execution_plan(
                make_one_loop_function(
                    lambda arr, i, temp: [
                        Assignment(Reference(temp), make_integer(2), LOCATION)
                    ],
                    after=(after,),
                )
            )


def test_redefinition_after_region_kills_previous_private_value():
    temp = Symbol(3, "temp", ScalarType.REAL)
    result = Symbol(4, "result", ScalarType.REAL)
    after = (
        Assignment(Reference(temp), make_integer(3), LOCATION),
        Assignment(Reference(result), Reference(temp), LOCATION),
    )
    plan = build_execution_plan(
        make_one_loop_function(
            lambda arr, i, temp: [
                Assignment(Reference(temp), make_integer(2), LOCATION)
            ],
            after=after,
        )
    )
    assert len(plan.regions) == 1


def test_an_inner_dimension_dependence_runs_its_loop_inside_each_parallel_iteration():
    arr = Symbol(0, "arr", ScalarType.REAL, 2, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    j = Symbol(2, "j", ScalarType.INTEGER)
    i = Symbol(3, "i", ScalarType.INTEGER)

    def plan(read):
        assignment = Assignment(
            ArrayAccess(arr, (Reference(i), Reference(j))),
            ArrayAccess(arr, read),
            LOCATION,
        )
        inner = Loop(
            i, make_integer(2), Reference(n), Block((assignment,)), LOCATION
        )
        outer = Loop(
            j, make_integer(2), Reference(n), Block((inner,)), LOCATION
        )
        return outer, build_execution_plan(
            make_function((outer,), (arr, n, j, i), (arr, n))
        )

    # Each column depends on itself only: the columns are parallel, the loop
    # down a column is not.
    outer, along = plan(
        (Binary("-", Reference(i), make_integer(1)), Reference(j))
    )
    (region,) = along.regions
    assert region.loops == (outer,)

    # Each row depends on itself only, column after column: the rows are
    # parallel, with the loop over the columns inside each of them.
    outer, across = plan(
        (Reference(i), Binary("-", Reference(j), make_integer(1)))
    )
    (region,) = across.regions
    assert [item.iterator for item in region.loops] == [i]
    (inside,) = region.body.statements
    assert isinstance(inside, Loop)
    inner = narrow(outer.body.statements[0], Loop)
    assert (inside.iterator, inside.body) == (j, inner.body)

    # An element that depends on the one before in both directions can run in
    # parallel neither way.
    with pytest.raises(CompilationError, match="RAW"):
        plan(
            (
                Binary("-", Reference(i), make_integer(1)),
                Binary("-", Reference(j), make_integer(1)),
            )
        )


def test_every_loop_that_carries_nothing_is_parallel_wherever_it_stands_in_the_nest():
    arr = Symbol(0, "arr", ScalarType.REAL, 3, "inout", True)
    flux = Symbol(1, "flux", ScalarType.REAL, 3, "in", True)
    n = Symbol(2, "n", ScalarType.INTEGER, intent="in", parameter=True)
    k, j, i = (
        Symbol(3 + number, name, ScalarType.INTEGER)
        for number, name in enumerate("kji")
    )

    def plan(*neighbour):
        """
        Plan a nest whose iterations each take a flux from their element and
        give it to a neighbour.
        """
        here = ArrayAccess(arr, (Reference(i), Reference(j), Reference(k)))
        there = ArrayAccess(arr, neighbour)
        moved = ArrayAccess(flux, (Reference(i), Reference(j), Reference(k)))
        body = Block(
            (
                Assignment(here, Binary("-", here, moved), LOCATION),
                Assignment(there, Binary("+", there, moved), LOCATION),
            )
        )
        loops = [Loop(i, make_integer(1), Reference(n), body, LOCATION)]
        loops.insert(
            0,
            Loop(
                j, make_integer(1), Reference(n), Block((loops[0],)), LOCATION
            ),
        )
        loops.insert(
            0,
            Loop(
                k, make_integer(1), Reference(n), Block((loops[0],)), LOCATION
            ),
        )
        return body, build_execution_plan(
            make_function((loops[0],), (arr, flux, n, k, j, i), (arr, flux, n))
        )

    # The neighbour is the next one along the middle loop: only that loop hands
    # anything on.
    # The two around and inside it are parallel, and it runs in each of their
    # iterations.
    body, middle = plan(
        Reference(i), Binary("+", Reference(j), make_integer(1)), Reference(k)
    )
    (region,) = middle.regions
    assert [item.iterator for item in region.loops] == [k, i]
    (inside,) = region.body.statements
    assert isinstance(inside, Loop)
    assert (inside.iterator, inside.body) == (j, body)

    # Along the first loop: it goes inside, since every other loop is parallel
    # then.
    _, first = plan(
        Reference(i), Reference(j), Binary("+", Reference(k), make_integer(1))
    )
    (region,) = first.regions
    assert [item.iterator for item in region.loops] == [j, i]

    # Along the first and the last: the middle loop alone could be parallel with
    # the first inside, but the body of the first may do better on its own, so
    # the nest as a whole is refused.
    with pytest.raises(CompilationError, match="WAW|RAW|WAR"):
        plan(
            Binary("+", Reference(i), make_integer(1)),
            Reference(j),
            Binary("+", Reference(k), make_integer(1)),
        )


@pytest.mark.parametrize(
    ("read", "mapped", "source"),
    [
        # Along the innermost loop: the region's loops keep the source's order.
        ("a(i-1,j,k)", ["k", "j"], []),
        # Along the middle loop: it runs inside, and stands between the others
        # in the source.
        ("a(i,j-1,k)", ["k", "i"], ["k", "j", "i"]),
        # Along the outermost loop: it runs inside the others.
        ("a(i,j,k-1)", ["j", "i"], ["k", "j", "i"]),
    ],
)
def test_a_region_that_runs_a_loop_inside_keeps_the_source_order_of_the_nest(
    tmp_path, read, mapped, source
):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:,:,:)
            integer,intent(in)::n
            integer::i,j,k"""),
        dedent(f"""\
            do k=2,n
            do j=2,n
            do i=2,n
            a(i,j,k)={read}
            enddo
            enddo
            enddo"""),
    )
    (region,) = plan.regions
    assert [loop.iterator.name for loop in region.loops] == mapped
    assert [loop.iterator.name for loop in region.source_loops] == source


def test_unknown_indirect_write_and_undefined_bound_are_rejected():
    def make_body(arr, i, temp):
        return [
            Assignment(
                ArrayAccess(arr, (ArrayAccess(arr, (Reference(i),)),)),
                make_integer(2),
                LOCATION,
            )
        ]

    with pytest.raises(CompilationError, match="subscripts must be INTEGER"):
        build_execution_plan(make_one_loop_function(make_body))

    i = Symbol(2, "i", ScalarType.INTEGER)
    with pytest.raises(CompilationError, match="read before definition"):
        build_execution_plan(
            make_one_loop_function(lambda arr, i, temp: [], upper=Reference(i))
        )


def test_affine_host_integer_and_size_bounds():
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    host = Assignment(
        Reference(limit), Binary("+", Reference(n), make_integer(1)), LOCATION
    )
    stmt = Assignment(
        ArrayAccess(arr, (Reference(i),)), make_integer(1), LOCATION
    )
    loop = Loop(i, make_integer(1), Reference(limit), Block((stmt,)), LOCATION)
    report = (
        build_execution_plan(
            make_function((host, loop), (arr, n, i, limit), (arr, n))
        )
        .regions[0]
        .report
    )
    assert "p1" in report.domain


# Each specification lists, for each statement, its accesses as
# (storage name, subscript offset).
# An offset of None is the constant subscript 0.
ACCESS_CASES = [
    ([[("A", 0)]], [[("A", 0)]]),
    ([[("A", -1)]], [[("A", 0)]]),
    ([[("A", 1)]], [[("A", 0)]]),
    ([[]], [[("A", None)]]),
    ([[("B", 1)]], [[("A", 0)]]),
    ([[("A", 0)], [("T", 0)]], [[("T", 0)], [("A", 0)]]),
    ([[], [("A", -1)]], [[("A", 0)], [("B", 0)]]),
]


@pytest.mark.parametrize(("reads_spec", "writes_spec"), ACCESS_CASES)
@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_isl_conflict_relations_match_brute_force(reads_spec, writes_spec, n):
    def build_access_map(spec):
        clauses = []
        for statement, accesses in enumerate(spec):
            for storage, offset in accesses:
                index = "0" if offset is None else f"i + {offset}"
                clauses.append(
                    f"S{statement}[i] -> {storage}[{index}] : 0 <= i < n"
                )
        return isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, "[n] -> { " + "; ".join(clauses) + " }"
        )

    schedule = isl.UnionMap.read_from_str(
        isl.DEFAULT_CONTEXT,
        "[n] -> { "
        + "; ".join(
            f"S{s}[i] -> T[i,{s}] : 0 <= i < n" for s in range(len(reads_spec))
        )
        + " }",
    )
    actual = find_ordered_conflicts(
        build_access_map(reads_spec), build_access_map(writes_spec), schedule
    )
    instances = [(s, i) for i in range(n) for s in range(len(reads_spec))]

    def collect_accesses(spec, instance):
        s, i = instance
        return {
            (storage, 0 if offset is None else i + offset)
            for storage, offset in spec[s]
        }

    parameter = isl.Set.read_from_str(
        isl.DEFAULT_CONTEXT, f"[n] -> {{ : n = {n} }}"
    )
    for kind, source, sink in (
        ("RAW", writes_spec, reads_spec),
        ("WAR", reads_spec, writes_spec),
        ("WAW", writes_spec, writes_spec),
    ):
        expected_pairs = [
            (a, b)
            for a, b in product(instances, repeat=2)
            if (a[1], a[0]) < (b[1], b[0])
            and collect_accesses(source, a) & collect_accesses(sink, b)
        ]
        expected = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT,
            "[n] -> { "
            + "; ".join(
                f"S{a[0]}[{a[1]}] -> S{b[0]}[{b[1]}] : n = {n}"
                for a, b in expected_pairs
            )
            + " }",
        )
        assert actual[kind].intersect_params(parameter).is_equal(expected), kind


@pytest.mark.parametrize(
    "bound_source", ["private", "outer_iterator", "inner_iterator"]
)
def test_inner_bounds_cannot_change_even_with_a_prior_host_definition(
    bound_source,
):
    arr = Symbol(0, "arr", ScalarType.REAL, 2, "inout", True)
    i = Symbol(1, "i", ScalarType.INTEGER)
    j = Symbol(2, "j", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    symbol = {"private": limit, "outer_iterator": j, "inner_iterator": i}[
        bound_source
    ]
    host = Assignment(Reference(symbol), make_integer(3), LOCATION)
    body = [
        Assignment(
            ArrayAccess(arr, (Reference(i), Reference(j))),
            make_integer(1),
            LOCATION,
        )
    ]
    if bound_source == "private":
        body.insert(0, Assignment(Reference(limit), make_integer(1), LOCATION))
    inner = Loop(
        i, make_integer(1), Reference(symbol), Block(tuple(body)), LOCATION
    )
    outer = Loop(j, make_integer(1), make_integer(3), Block((inner,)), LOCATION)
    function = make_function((host, outer), (arr, i, j, limit), (arr,))
    if bound_source == "outer_iterator":
        region = build_execution_plan(function).regions[0]
        assert len(region.loops) == 1
        assert region.body.statements == (inner,)
    else:
        with pytest.raises(CompilationError, match="per-iteration definition"):
            build_execution_plan(function)


def test_nonaffine_host_integer_is_a_frozen_invariant_parameter():
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    host = Assignment(
        Reference(limit), Binary("/", Reference(n), make_integer(2)), LOCATION
    )
    stmt = Assignment(
        ArrayAccess(arr, (Reference(i),)), make_integer(1), LOCATION
    )
    loop = Loop(i, make_integer(1), Reference(limit), Block((stmt,)), LOCATION)
    function = make_function((host, loop), (arr, n, i, limit), (arr, n))
    region = build_execution_plan(function).regions[0]
    assert "h0_3" in region.report.domain
    assert limit in region.captured_symbols


def plan_entry(tmp_path, declarations, body, arguments="a,n"):
    source = tmp_path / "generalized.f90"
    source.write_text(
        dedent("""\
            ! kernels
            module generalized
            integer,parameter :: knd=kind(1.d0)
            contains
            ! kernel
            subroutine entry({arguments})
            {declarations}
            {body}
            end subroutine
            end module
            """).format(
            arguments=arguments, declarations=declarations, body=body
        )
    )
    return build_execution_plan(lower_file(source, "entry"))


@pytest.mark.parametrize("step", [2, -2, 3, -3])
def test_exact_constant_stride_can_remove_neighbor_conflict(tmp_path, step):
    first, last = (1, 9) if step > 0 else (9, 1)
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n
            integer::i"""),
        dedent(f"""\
            do i={first},{last},{step}
            a(i)=a(i-1)
            enddo"""),
    )
    assert len(plan.regions) == 1
    assert "mod" in plan.regions[0].report.domain


@pytest.mark.parametrize("step", [2, -2, 3, -3])
def test_real_dependence_follows_signed_stride_order(tmp_path, step):
    first, last = (1, 9) if step > 0 else (9, 1)
    with pytest.raises(CompilationError, match="RAW"):
        plan_entry(
            tmp_path,
            dedent("""\
                real(knd),intent(inout)::a(:)
                integer,intent(in)::n
                integer::i"""),
            dedent(f"""\
                do i={first},{last},{step}
                a(i)=a(i-({step}))
                enddo"""),
        )


def test_variable_stride_schedule_keeps_both_execution_directions(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n,step
            integer::i"""),
        dedent("""\
            do i=1,n,step
            a(i)=a(i)+1.0_knd
            enddo"""),
        "a,n,step",
    )
    schedule = plan.regions[0].report.schedule
    assert "q0" in schedule
    assert "-q0" in schedule


def test_carried_sequential_integer_cannot_be_frozen_to_first_iteration(
    tmp_path,
):
    with pytest.raises(CompilationError, match="WAW"):
        plan_entry(
            tmp_path,
            dedent("""\
                real(knd),intent(inout)::a(:)
                integer,intent(in)::n
                integer::i,j,t"""),
            dedent("""\
                do i=1,n
                t=i
                do j=1,2
                t=t+1
                a(t)=1.0_knd
                enddo
                enddo"""),
        )


def test_reused_sequential_iterator_keeps_each_lexical_coordinate(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:,:)
            integer,intent(in)::n
            integer::i,j"""),
        dedent("""\
            do i=1,n
            a(i,1)=0.0_knd
            do j=1,3
            a(i,j)=a(i,j)+1.0_knd
            enddo
            do j=3,1,-1
            a(i,j)=a(i,j)+2.0_knd
            enddo
            enddo"""),
    )
    region = plan.regions[0]
    assert len(region.loops) == 1
    assert "q1" in region.report.writes
    assert "q2" in region.report.writes


def test_zero_trip_sequential_body_does_not_define_a_private_scalar(tmp_path):
    with pytest.raises(CompilationError, match="per-iteration definition"):
        plan_entry(
            tmp_path,
            dedent("""\
                real(knd),intent(inout)::a(:,:)
                integer,intent(in)::n
                integer::i,j
                real(knd)::t"""),
            dedent("""\
                do i=1,n
                a(i,1)=0.0_knd
                do j=2,1
                t=1.0_knd
                enddo
                a(i,1)=t
                enddo"""),
        )


def test_square_certificate_collects_invariant_operand_parameters(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n,shift
            integer::i,t"""),
        dedent("""\
            do i=1-shift,n-shift
            t=i+shift
            a(t*t)=a(t*t)+1.0_knd
            enddo"""),
        "a,n,shift",
    )
    assert len(plan.regions) == 1
    assert "p2" in plan.regions[0].report.domain


def lower_step(tmp_path, declarations, body, arguments="a"):
    """
    Lower the subroutine `step` of a module, which takes the arguments and
    declares `integer, intent(inout) :: a(:)` and the declarations.
    """
    source = tmp_path / "step.f90"
    source.write_text(
        dedent("""\
            module m
            implicit none
            contains
            subroutine step({arguments})
            integer, intent(inout) :: a(:)
            {declarations}
            {body}
            end subroutine
            end module
            """).format(
            arguments=arguments, declarations=declarations, body=body
        )
    )
    return lower_file(source, "step")


def lower_square_through_r(tmp_path, dtype, r_value, k_value):
    """
    Lower a nest whose iterations write `a((k-16777215)*(k-16777215))`, where
    `r` of the type `dtype` is `r_value` and `k` is `k_value`.

    With `16777216 + i` for `r` and `r` for `k`, the iterations write `a(1)`
    and `a(4)` where `r` is an INTEGER. A REAL(4) rounds `16777217` to
    `16777216`, so both write `a(1)` where `r` is one.
    """
    return lower_step(
        tmp_path,
        dedent("""\
            integer :: i, k
            {dtype} :: r""").format(dtype=dtype),
        dedent(f"""\
            do i = 0, 1
            r = {r_value}
            k = {k_value}
            a((k-16777215)*(k-16777215)) = i
            end do"""),
    )


def plan_at(function, level):
    """
    Plan the function alone where `level` is None, and else as preparing it at
    that optimization level does.
    """
    if level is None:
        return build_execution_plan(function)
    _, plan = prepare_function(
        function, options=CompilerOptions(opt_level=level)
    )
    return plan


@pytest.mark.parametrize("level", [None, 0, 1])
def test_square_through_integer_scalars_is_one_region(tmp_path, level):
    function = lower_square_through_r(tmp_path, "integer", "16777216 + i", "r")
    plan = plan_at(function, level)
    assert len(plan.regions) == 1
    assert not plan.regions[0].assumptions


@pytest.mark.parametrize("level", [None, 0, 1])
@pytest.mark.parametrize(
    ("r_value", "k_value"),
    [("16777216 + i", "r"), ("real(16777216 + i, 4)", "int(r)")],
    ids=["by assignment", "by intrinsics"],
)
def test_square_through_real_scalar_keeps_rounding(
    tmp_path, r_value, k_value, level
):
    function = lower_square_through_r(tmp_path, "real(4)", r_value, k_value)
    with pytest.raises(ParallelizationError, match="WAW"):
        plan_at(function, level)


def lower_read_through_k(tmp_path, declarations, conversions):
    """
    Lower a nest whose iterations each set `a(i)` from `a(k)`, where the
    statements `conversions` give `k` a value of the argument `n`.
    """
    return lower_step(
        tmp_path,
        dedent("""\
            integer, intent(in) :: n, m
            integer :: i, k
            {declarations}""").format(declarations=declarations),
        dedent("""\
            do i = 1, m
            {conversions}
            a(i) = a(k) + 1
            end do""").format(conversions=conversions),
        "a, n, m",
    )


@pytest.mark.parametrize(
    ("declarations", "by_assignment", "by_intrinsics"),
    [
        (
            "real(4) :: r",
            dedent("""\
                r = n
                k = r"""),
            dedent("""\
                r = real(n, 4)
                k = int(r)"""),
        ),
        (
            dedent("""\
                real(4) :: r
                real(8) :: d"""),
            dedent("""\
                d = n
                r = d
                k = r"""),
            dedent("""\
                d = real(n, 8)
                r = real(d, 4)
                k = int(r)"""),
        ),
    ],
    ids=["REAL(4)", "REAL(8) then REAL(4)"],
)
def test_condition_reads_value_as_assignments_convert_it(
    tmp_path, declarations, by_assignment, by_intrinsics
):
    # `k` is `n` rounded to REAL(4), which a condition on `n` itself misses.
    (assigned,) = build_execution_plan(
        lower_read_through_k(tmp_path, declarations, by_assignment)
    ).regions
    (converted,) = build_execution_plan(
        lower_read_through_k(tmp_path, declarations, by_intrinsics)
    ).regions
    assert converted.assumptions
    assert assigned.assumptions == converted.assumptions


def lower_scalar_after_inner_loop(
    tmp_path, upper="2", assignment="t = i + j", before=""
):
    """
    Lower a nest whose iterations set `a(i)` to `t` after an inner loop
    `do j = 1, upper` around `assignment`, with `before` ahead of the nest.

    As written by default, the nest sets `a` to `[3, 4, 5, 6]`.
    """
    return lower_step(
        tmp_path,
        dedent("""\
            integer, intent(in) :: n
            integer :: i, j, t"""),
        dedent(f"""\
            {before}
            do i = 1, 4
            do j = 1, {upper}
            {assignment}
            end do
            a(i) = t
            end do"""),
        "a, n",
    )


@pytest.mark.parametrize("level", [None, 0, 1])
def test_scalar_set_in_nonempty_inner_loop_is_defined_after_it(tmp_path, level):
    (region,) = plan_at(lower_scalar_after_inner_loop(tmp_path), level).regions
    assert [loop.iterator.name for loop in region.loops] == ["i"]
    assert not region.assumptions


# Inner loops that may leave `t` as it was: one may have no iteration, the
# other assigns `t` on one path only.
SOMETIMES_SET = pytest.mark.parametrize(
    ("upper", "assignment"),
    [("n", "t = i + j"), ("2", "if (j > 1) t = i + j")],
    ids=["may be empty", "under condition"],
)


@pytest.mark.parametrize("level", [None, 0, 1])
@SOMETIMES_SET
def test_scalar_sometimes_set_in_inner_loop_fails_semantic_check(
    tmp_path, upper, assignment, level
):
    function = lower_scalar_after_inner_loop(tmp_path, upper, assignment)
    with pytest.raises(
        CompilationError,
        match="Scalar 't' is read before its per-iteration definition; loop-written scalar is live after the region but its loop may be empty",
    ):
        plan_at(function, level)


@pytest.mark.parametrize("level", [None, 0, 1])
@SOMETIMES_SET
def test_scalar_sometimes_set_in_inner_loop_is_not_defined_after_it(
    tmp_path, upper, assignment, level
):
    # With `t` set before the nest, the semantic check passes it.
    function = lower_scalar_after_inner_loop(
        tmp_path, upper, assignment, before="t = 0"
    )
    with pytest.raises(
        ParallelizationError,
        match="Scalar 't' is read before its per-iteration definition",
    ):
        plan_at(function, level)


def test_readonly_indirect_gather_can_be_parallel(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(out)::a(:)
            real(knd),intent(in)::src(:)
            integer,intent(in)::indices(:),n
            integer::i"""),
        dedent("""\
            do i=1,n
            a(i)=src(indices(i))
            enddo"""),
        "a,src,indices,n",
    )
    assert len(plan.regions) == 1


def test_size_bounds_stay_rectangular_when_array_data_is_written(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:,:)
            integer,intent(in)::n
            integer::i,j"""),
        dedent("""\
            do j=1,size(a,2)
            do i=1,size(a,1)
            a(i,j)=1.0_knd
            enddo
            enddo"""),
    )
    assert len(plan.regions[0].loops) == 2


def test_constant_integer_stride_expression_keeps_exact_congruence(tmp_path):
    plan = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n
            integer::i"""),
        dedent("""\
            do i=1,9,4/2
            a(i)=a(i-1)
            enddo"""),
    )
    assert not plan.regions[0].report.conservative


class Instance(NamedTuple):
    """
    One run of a statement, and the elements `a(i, j)` it reads and writes,
    as pairs `(i, j)`.
    """

    # The statement and the values of its iterators, as ISL writes them, such
    # as `S1[2,3]`.
    name: str

    reads: set[tuple[int, int]]
    writes: set[tuple[int, int]]


def test_structured_conflicts_match_bruteforce_lexical_execution(tmp_path):
    region = plan_entry(
        tmp_path,
        dedent("""\
            real(knd),intent(inout)::a(:,:)
            integer,intent(in)::n
            integer::i,j"""),
        dedent("""\
            do i=1,3
            a(i,1)=a(i,1)+1.0_knd
            do j=3,1,-1
            a(i,j)=a(i,j)+2.0_knd
            enddo
            a(i,2)=a(i,1)
            enddo"""),
    ).regions[0]
    instances = []
    for i in range(1, 4):
        instances.append(Instance(f"S0[{i}]", {(i, 1)}, {(i, 1)}))
        instances.extend(
            Instance(f"S1[{i},{j}]", {(i, j)}, {(i, j)}) for j in (3, 2, 1)
        )
        instances.append(Instance(f"S2[{i}]", {(i, 1)}, {(i, 2)}))
    for kind, source, sink in (
        ("raw", "writes", "reads"),
        ("war", "reads", "writes"),
        ("waw", "writes", "writes"),
    ):
        clauses = [
            f"{earlier.name} -> {later.name}"
            for index, earlier in enumerate(instances)
            for later in instances[index + 1 :]
            if getattr(earlier, source) & getattr(later, sink)
        ]
        expected = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, "{ " + "; ".join(clauses) + " }"
        )
        actual = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, getattr(region.report, kind)
        )
        assert actual.is_equal(expected), kind
