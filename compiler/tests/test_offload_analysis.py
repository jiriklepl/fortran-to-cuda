"""Physical footprints of plan regions never weaken compiler proofs."""

import re
from itertools import product
from textwrap import dedent

import pytest

from compiler.analysis import build_execution_plan
from compiler.driver.options import CompilerOptions
from compiler.emission.cuda.entry_analysis import EntryAnalysis
from compiler.frontend import lower_file
from compiler.ir import (
    CompilationError,
)
from compiler.ir.nodes import format_expr
from compiler.tests.ir_support import evaluate, lower_name, narrow


def analyze(tmp_path, declarations, body) -> EntryAnalysis:
    """
    Compile a subroutine `work` and build the unit of each region of its plan.

    A unit is a region with the footprints of its arrays; the result's `units`
    hold them by region id.
    The subroutine takes the arrays `a` and `b`, and the scalars `n` and `m`
    where `body` names them; `declarations` declares the rest.
    """
    source = tmp_path / "physical.f90"

    # Footprint fixtures need only the scalars their body actually consumes.
    scalars = [
        name
        for name in ("n", "m")
        if re.search(r"\b" + name + r"\b", body, re.I)
    ]

    dummy_arguments = ",".join(["a", "b", *scalars])
    scalar_declarations = (
        "integer, intent(in) :: " + ",".join(scalars) + "\n" if scalars else ""
    )
    source.write_text(f"""\
module physical
contains
subroutine work({dummy_arguments})
{scalar_declarations}{declarations}
{body}
end subroutine
end module
""")
    function = lower_file(source, "work")
    plan = build_execution_plan(function, options=CompilerOptions(opt_level=0))
    return EntryAnalysis.analyze(function, plan)


def enumerate_points(box, scalars, dimensions):
    def evaluate_bound(expression):
        value = evaluate(
            expression, scalars, key=lower_name, extents=dimensions
        )
        return narrow(value, int)

    return set(
        product(
            *(
                range(evaluate_bound(lo), evaluate_bound(hi) + 1)
                for lo, hi in zip(box.lower, box.upper, strict=True)
            )
        )
    )


def find_footprint(analysis, name, unit=0):
    return next(
        value
        for value in analysis.units[unit].footprints
        if value.symbol.name.lower() == name
    )


RANK1 = dedent("""\
    real, intent(inout) :: a(:)
    real, intent(in) :: b(:)
    integer :: i,j,t""")
RANK2 = dedent("""\
    real, intent(inout) :: a(:,:)
    real, intent(in) :: b(:,:)
    integer :: i,j,k,t""")


@pytest.mark.parametrize(
    ("body", "incoming"),
    [
        ("a(i)=b(i)\na(i)=a(i)*2", False),
        ("a(i)=a(i)+b(i)\na(i)=a(i)*2", True),
        (
            dedent("""\
                if (b(i)>0) then
                a(i)=b(i)
                endif
                a(i)=a(i)*2"""),
            True,
        ),
        (
            dedent("""\
                a(i)=b(i)
                t=i
                a(t)=a(t)*2"""),
            False,
        ),
    ],
)
def test_same_iteration_definition_does_not_require_incoming_replica(
    tmp_path, body, incoming
):
    loop = f"""\
do i=1,n
{body}
end do"""
    analysis = analyze(tmp_path, RANK1, loop)
    result = find_footprint(analysis, "a")
    assert bool(result.reads or result.full_read) is incoming
    assert result.writes


def test_physical_affine_signed_permutation_matches_enumerated_accesses(
    tmp_path,
):
    analysis = analyze(
        tmp_path,
        RANK2,
        dedent("""\
            do j=1,m
            do i=2,n
            a(n-i+2,j+1)=b(j,i)
            end do
            end do"""),
    )
    scalars, dimensions = {"n": 5, "m": 3}, {"a": (6, 5), "b": (5, 6)}
    destination = find_footprint(analysis, "a")
    source = find_footprint(analysis, "b")
    assert destination.exact
    assert source.exact
    assert enumerate_points(destination.writes[0], scalars, dimensions) == {
        (7 - i, j + 1) for j in range(1, 4) for i in range(2, 6)
    }
    assert enumerate_points(source.reads[0], scalars, dimensions) == {
        (j, i) for j in range(1, 4) for i in range(2, 6)
    }


def test_opposite_planes_remain_finite_union_not_whole_volume(tmp_path):
    declarations = dedent("""\
        real, intent(inout) :: a(:,:,:)
        real, intent(in) :: b(:,:)
        integer :: i,j""")
    analysis = analyze(
        tmp_path,
        declarations,
        dedent("""\
            do j=1,m
            do i=1,n
            a(i,j,1)=b(i,j)
            a(i,j,n)=b(i,j)
            end do
            end do"""),
    )
    result = find_footprint(analysis, "a")
    assert len(result.writes) == 2
    scalars, dimensions = {"n": 5, "m": 3}, {"a": (5, 3, 5), "b": (5, 3)}
    transferred = set().union(
        *(enumerate_points(box, scalars, dimensions) for box in result.writes)
    )
    assert len(transferred) == 30
    assert {point[2] for point in transferred} == {1, 5}
    assert len(find_footprint(analysis, "b").reads) == 1


REVERSE = dedent("""\
    do i=n,2,-1
    a(i)=b(i-1)
    end do""")


@pytest.mark.parametrize(
    (
        "declarations",
        "body",
        "array",
        "access",
        "scalars",
        "dimensions",
        "points",
    ),
    [
        pytest.param(
            RANK1,
            REVERSE,
            "a",
            "writes",
            {"n": 6},
            {},
            {(i,) for i in range(2, 7)},
            id="reverse_unit_stride_preserves_physical_bounds-writes",
        ),
        pytest.param(
            RANK1,
            REVERSE,
            "b",
            "reads",
            {"n": 6},
            {},
            {(i,) for i in range(1, 6)},
            id="reverse_unit_stride_preserves_physical_bounds-reads",
        ),
        pytest.param(
            RANK1,
            dedent("""\
                do i=1,n
                t=i+1
                a(t)=b(i)
                end do"""),
            "a",
            "writes",
            {"n": 4},
            {},
            {(2,), (3,), (4,), (5,)},
            id="private_affine_index_is_resolved",
        ),
        pytest.param(
            RANK1,
            dedent("""\
                do i=1,min(n,size(a,1))
                a(i)=b(i)
                end do"""),
            "a",
            "writes",
            {"n": 8},
            {"a": (4,)},
            {(1,), (2,), (3,), (4,)},
            id="descriptor_minimum_bound_limits_box",
        ),
        # m=0 empties the unit but the projected read box has n elements.
        pytest.param(
            dedent("""\
                real, intent(inout) :: a(:,:)
                real, intent(in) :: b(:)
                integer :: i,j"""),
            dedent("""\
                do j=1,m
                do i=1,n
                a(i,j)=b(i)
                end do
                end do"""),
            "b",
            "reads",
            {"n": 5, "m": 0},
            {},
            {(i,) for i in range(1, 6)},
            id="unused_loop_axis_still_guards_read_box",
        ),
    ],
)
def test_footprint_box_points(
    tmp_path, declarations, body, array, access, scalars, dimensions, points
):
    analysis = analyze(tmp_path, declarations, body)
    footprint = find_footprint(analysis, array)
    if access == "writes":
        assert not footprint.full_write
        (box,) = footprint.writes
    else:
        assert not footprint.full_read
        (box,) = footprint.reads
    assert enumerate_points(box, scalars, dimensions) == points


@pytest.mark.parametrize(
    ("declarations", "body", "full_write", "full_read"),
    [
        pytest.param(
            RANK1,
            dedent("""\
                do i=1,n,2
                a(i)=b(i)
                end do"""),
            True,
            True,
            id="nonunit_stride_is_full_array_footprint_not_legality_rejection",
        ),
        # A REAL may round `i+1`.
        # No iteration box bounds what `b(t)` reads.
        *[
            pytest.param(
                dedent("""\
                    real, intent(inout) :: a(:)
                    real, intent(in) :: b(:)
                    integer :: i,j,t
                    real :: r"""),
                dedent(f"""\
                    do i=1,n
                    r=i+1
                    t={t_value}
                    a(i)=b(t)
                    end do"""),
                False,
                True,
                id=f"index_through_real_scalar_reads_whole_array-{t_value}",
            )
            for t_value in ("r", "int(r)")
        ],
        pytest.param(
            RANK2,
            dedent("""\
                do i=1,n
                t=1
                do j=1,m
                a(i,j)=b(i,j)+t
                end do
                end do"""),
            True,
            True,
            id="imperfect_sequential_loop_uses_full_footprints",
        ),
        pytest.param(
            RANK2,
            dedent("""\
                do i=1,n
                a(i,i)=b(i,i)
                end do"""),
            True,
            True,
            id="repeated_iterator_in_array_axes_is_not_rectangle",
        ),
    ],
)
def test_whole_array_footprints(
    tmp_path, declarations, body, full_write, full_read
):
    analysis = analyze(tmp_path, declarations, body)
    assert find_footprint(analysis, "a").full_write is full_write
    assert find_footprint(analysis, "b").full_read is full_read


def test_squared_indices_never_reuse_injective_dependence_surrogates(tmp_path):
    analysis = analyze(
        tmp_path,
        RANK1,
        dedent("""\
            do i=1,n
            a(i*i)=b(i*i)
            end do"""),
    )

    # A nonconservative legality proof is not an exact physical address map.
    assert not analysis.units[0].region.report.conservative
    assert find_footprint(analysis, "a").full_write
    assert find_footprint(analysis, "b").full_read


def test_private_affine_index_substitution_uses_current_definition(tmp_path):
    analysis = analyze(
        tmp_path,
        RANK1,
        dedent("""\
            do i=1,n
            t=i+1
            a(i)=b(t)
            t=i+2
            a(i)=a(i)+b(t)
            end do"""),
    )
    source = find_footprint(analysis, "b")
    assert not source.full_read
    assert len(source.reads) == 2
    assert {
        evaluate(box.lower[0], {}, key=lower_name) for box in source.reads
    } == {2, 3}


def test_conditional_writes_preserve_holes_and_mark_upper_bounds(tmp_path):
    body = dedent("""\
        do i=1,n
        if (b(i)>0) then
        a(i)=b(i)
        end if
        end do""")
    analysis = analyze(tmp_path, RANK1, body)
    destination = find_footprint(analysis, "a")
    assert not destination.exact
    assert destination.writes


def test_zero_divisor_is_rejected(tmp_path):
    with pytest.raises(CompilationError, match="division by zero"):
        analyze(
            tmp_path,
            RANK1,
            dedent("""\
                do i=1,n/0
                a(i)=b(i)
                end do"""),
        )


def test_read_box_preserves_invariant_offset_order(tmp_path):
    analysis = analyze(
        tmp_path,
        RANK1,
        dedent("""\
            do i=1,n
            t=i+(min(n,m)+1)
            a(i)=b(t)
            end do"""),
    )
    (box,) = find_footprint(analysis, "b").reads
    assert (
        format_expr(box.lower[0], lambda symbol: symbol.name)
        == "(1 + (min(n, m) + 1))"
    )
    assert (
        format_expr(box.upper[0], lambda symbol: symbol.name)
        == "(n + (min(n, m) + 1))"
    )


def test_reads_of_one_section_through_different_loops_are_one_box(tmp_path):
    # Over a square, b(i,j), b(j,i) and b(n+1-i,j) all read the same section: it
    # is computed and checked once.
    analysis = analyze(
        tmp_path,
        RANK2,
        dedent("""\
            do j=1,n
            do i=1,n
            a(i,j)=b(i,j)+b(j,i)+b(n+1-i,j)
            end do
            end do"""),
    )
    source = find_footprint(analysis, "b")
    assert len(source.reads) == 1
    assert enumerate_points(
        source.reads[0], {"n": 4}, {"a": (4, 4), "b": (4, 4)}
    ) == set(product(range(1, 5), repeat=2))


def test_empty_mapped_rows_leave_holes_in_outer_writes(tmp_path):
    analysis = analyze(
        tmp_path,
        RANK1,
        dedent("""\
            do j=1,n
              do i=1,mod(j,2)
                a(j)=b(j)
              end do
            end do"""),
    )
    assert not find_footprint(analysis, "a").exact


def test_interchange_keeps_sequential_rows_inside_their_outer_loop(tmp_path):
    analysis = analyze(
        tmp_path,
        RANK2,
        dedent("""\
            do j=1,n
              do i=1,j-1
                do k=1,n
                  a(k,j)=a(k,j)+i
                end do
              end do
            end do"""),
    )
    assert [loop.iterator.name for loop in analysis.units[0].region.loops] == [
        "j"
    ]


@pytest.mark.parametrize("start", ["j", "j+1", "i"])
def test_initial_value_cannot_supply_row_coordinate(tmp_path, start):
    analysis = analyze(
        tmp_path,
        RANK2,
        dedent(f"""\
            i=1
            j=1
            do j={start},n
              do i=j,n
                a(i,j)=b(i,j)
              end do
            end do"""),
    )
    assert [loop.iterator.name for loop in analysis.units[0].region.loops] == [
        "j"
    ]
