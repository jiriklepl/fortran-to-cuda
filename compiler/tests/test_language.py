"""Structured conditions, scalar logical values, and typed scalar intrinsics."""

from textwrap import dedent

import pytest

from compiler.analysis import ParallelizationError, build_execution_plan
from compiler.driver.options import CompilerOptions
from compiler.frontend import lower_file
from compiler.ir import (
    Assignment,
    CompilationError,
    ConditionalRegion,
    If,
    IntrinsicCall,
    ScalarType,
    walk_expr,
)
from compiler.tests.ir_support import narrow


def lower(tmp_path, body, declarations="", arguments="a,n"):
    """Write an entry whose statements are `body` to a file, and lower it."""
    path = tmp_path / "language.f90"
    path.write_text(
        dedent("""\
            ! kernels
            module language_case
            integer,parameter::knd=kind(1.d0)
            contains
            ! kernel
            subroutine entry({arguments})
            real(knd),intent(inout)::a(:)
            integer,intent(in)::n
            integer::i
            {declarations}
            {body}
            end subroutine
            end module
            """).format(
            arguments=arguments, declarations=declarations, body=body
        )
    )
    return lower_file(path, "entry")


def test_block_elseif_and_single_line_conditions_are_typed(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            if (n > 2) then
            a(1)=1
            else if(n==2)then
            a(1)=2
            else
            a(1)=3
            endif
            if(n/=0) a(1)=a(1)+1"""),
    )
    first, second = function.body.statements
    assert isinstance(first, If)
    assert isinstance(first.else_body.statements[0], If)
    assert isinstance(second, If)
    plan = build_execution_plan(function)
    assert all(isinstance(step, ConditionalRegion) for step in plan.steps)


def test_logical_expressions_and_scalar_arguments(tmp_path):
    function = lower(
        tmp_path,
        "flag = (.not.enabled .or. n>0) .eqv. .true.\nif(flag .neqv. .false.) a(1)=1",
        "logical,intent(in)::enabled\nlogical::flag",
        "a,n,enabled",
    )
    assert function.parameters[-1].dtype is ScalarType.LOGICAL
    assert len(build_execution_plan(function).steps) == 2


@pytest.mark.parametrize(
    "call",
    [
        "abs(-2)",
        "abs(-2.0)",
        "abs(-2.d0)",
        "min(1,2,3)",
        "max(1.d0,2.d0)",
        "sqrt(4.0)",
        "sqrt(4.d0)",
    ],
)
def test_intrinsics_have_resolved_numeric_result_types(tmp_path, call):
    function = lower(tmp_path, "a(1)=" + call)
    node = narrow(function.body.statements[0], Assignment).value
    assert isinstance(node, IntrinsicCall)
    assert node.dtype in (
        ScalarType.INTEGER,
        ScalarType.REAL32,
        ScalarType.REAL,
    )
    assert tuple(walk_expr(node))[0] is node
    build_execution_plan(function)


@pytest.mark.parametrize(
    ("body", "declarations", "message"),
    [
        ("if(n) a(1)=1", "", "IF condition"),
        ("a(1)=.true.", "", "compatible logical or numeric"),
        ("a(1)=.true.+1", "", "invalid operand"),
        ("a(1)=sqrt(1)", "", "invalid argument types"),
        ("a(1)=min(1,2.d0)", "", "invalid argument types"),
        ("a(1)=abs(.true.)", "", "invalid argument types"),
        ("a(1)=1", "logical::flags(:)", "LOGICAL arrays"),
    ],
)
def test_invalid_types_are_rejected(tmp_path, body, declarations, message):
    with pytest.raises(CompilationError, match=message):
        build_execution_plan(
            lower(tmp_path, body, declarations), options=CompilerOptions()
        )


def test_branch_definition_join_uses_intersection(tmp_path):
    function = lower(tmp_path, "if(n>0) t=1\na(1)=t", "real(knd)::t")
    with pytest.raises(CompilationError, match="read before definition"):
        build_execution_plan(function, options=CompilerOptions())
    function = lower(
        tmp_path,
        dedent("""\
            if(n>0) then
            t=1
            else
            t=2
            endif
            a(1)=t"""),
        "real(knd)::t",
    )
    assert len(build_execution_plan(function).steps) == 2


def test_private_branch_definitions_and_condition_reads(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            if(a(i)>0)then
            t=1
            else
            t=2
            endif
            a(i)=t
            enddo"""),
        "real(knd)::t",
    )
    region = build_execution_plan(function).regions[0]
    assert [symbol.name for symbol in region.private_symbols] == ["t"]
    assert [symbol.name for symbol in region.read_symbols] == ["a"]


def test_predicate_array_access_participates_in_dependence_proof(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=2,n
            if(a(i-1)>0) a(i)=1
            enddo"""),
    )
    with pytest.raises(ParallelizationError, match="RAW"):
        build_execution_plan(function)


def test_recursive_host_plan_retains_parallel_regions(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            if(n>0)then
            do i=1,n
            a(i)=1
            enddo
            else
            a(1)=2
            endif"""),
    )
    plan = build_execution_plan(function)
    assert isinstance(plan.steps[0], ConditionalRegion)
    assert len(plan.regions) == 1
    assert plan.regions[0] == plan.steps[0].then_plan.regions[0]


def test_host_branch_snapshots_have_distinct_symbolic_parameters(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            m=index(1)
            old=m
            if(n>0)then
            m=index(2)
            do i=old,m
            a(i)=1
            enddo
            endif"""),
        "integer,intent(in)::index(:)\ninteger::m,old",
        "a,n,index",
    )
    region = build_execution_plan(function).regions[0]
    import re

    snapshots = set(re.findall(r"h[0-9]+_[0-9]+", region.report.domain))
    assert len(snapshots) == 2


def test_many_argument_minmax_rendering_grows_linearly():
    from compiler.emission.common.c_family import render_expression
    from compiler.ir import Binary, Literal

    def render_max(count):
        arguments = tuple(
            Binary(
                "-",
                Literal(str(i) + ".0", ScalarType.REAL32),
                Literal("40.0", ScalarType.REAL32),
            )
            for i in range(1, count + 1)
        )
        return render_expression(
            IntrinsicCall("max", arguments, ScalarType.REAL32)
        )

    assert len(render_max(64)) < 10 * len(render_max(8))
    assert render_max(64).count("- 40.0f") == 64
