"""
Private arrays, constant arrays and fixed vectors disappear into ordered scalar
numerical IR.
"""

from textwrap import dedent

import pytest

from compiler.analysis import build_execution_plan
from compiler.frontend import lower_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    CompilationError,
    IntrinsicCall,
    Literal,
    Loop,
    PrivateArrayOrigin,
    Reference,
    ScalarType,
    walk_expr,
)
from compiler.tests.frontend_support import write_entry, write_module
from compiler.tests.ir_support import narrow


def write_source(tmp_path, declarations, body, *, helpers="", precision=8):
    specification = dedent("""\
        real({precision}),intent(in)::a(:)
        real({precision}),intent(inout)::b(:)
        integer,intent(in)::n,origin
        integer::i
        {declarations}""").format(
        precision=precision, declarations=declarations
    )
    entry = write_entry(
        specification,
        dedent("""\
            {body}
            {helpers}""").format(body=body, helpers=helpers),
        "a,b,n,origin",
        name="evaluate",
    )
    return write_module(
        tmp_path,
        entry,
        module="renamed_vectors",
        filename="bounded_vectors.f90",
        specification="implicit none",
    )


def collect_assignments(function):
    def visit(block):
        for item in block.statements:
            if isinstance(item, Assignment):
                yield item
            elif hasattr(item, "body"):
                yield from visit(item.body)
            else:
                yield from visit(item.then_body)
                yield from visit(item.else_body)

    return tuple(visit(function.body))


@pytest.mark.parametrize(
    ("precision", "dtype"), [(4, ScalarType.REAL32), (8, ScalarType.REAL)]
)
def test_constant_arrays_are_typed_constants_without_private_storage(
    tmp_path, precision, dtype
):
    path = write_source(
        tmp_path,
        f"""real({precision}),parameter::factor=0.5_{precision}
real({precision}),parameter::weights(-1:2)=[1._{precision},2._{precision},3._{precision},4._{precision}]
real({precision}),parameter::shifted(0:3)=weights*factor+1._{precision}
real({precision})::g(-2:1)""",
        """do i=1,n
g=shifted*a(i)
b(i)=sum(g)+real(lbound(weights,1)+ubound(weights,1)+size(weights),kind=8)
enddo""",
        precision=precision,
    )
    function = lower_file(path, "evaluate")
    plan = build_execution_plan(function)
    assert len(plan.regions) == 1
    assert not any(
        symbol.name.startswith(("weights", "shifted"))
        for symbol in function.symbols
    )
    private = [
        symbol for symbol in function.symbols if symbol.private_array_origin
    ]
    assert len(private) == 4
    assert {
        narrow(symbol.private_array_origin, PrivateArrayOrigin).bounds
        for symbol in private
    } == {((-2, 1),)}
    assert all(symbol.dtype is dtype for symbol in private)
    assert all(
        not getattr(item.value, "elements", None)
        for item in collect_assignments(function)
    )


def test_typed_constructor_converts_after_original_kind_arithmetic(tmp_path):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8),parameter::weights(3)=[real(8)::1._4/10._4,1._8/10._8,1]",
            dedent("""\
                do i=1,n
                b(i)=sum(weights*a(i))
                enddo"""),
        ),
        "evaluate",
    )
    expressions = [
        value
        for item in collect_assignments(function)
        for value in walk_expr(item.value)
    ]
    conversions = [
        value
        for value in expressions
        if isinstance(value, IntrinsicCall) and value.name == "real"
    ]
    assert any(
        value.dtype is ScalarType.REAL
        and isinstance(value.arguments[0], Binary)
        and value.arguments[0].operator == "/"
        and isinstance(value.arguments[0].left, Literal)
        and value.arguments[0].left.dtype is ScalarType.REAL32
        for value in conversions
    )
    assert any(
        value.dtype is ScalarType.REAL
        and isinstance(value.arguments[0], Literal)
        and value.arguments[0].dtype is ScalarType.INTEGER
        for value in conversions
    )


def test_negative_private_reverse_and_overlapping_assignment_snapshot(tmp_path):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8)::g(-2:1)",
            """do i=1,n
g=[1.d0,2.d0,3.d0,4.d0]
g(-1:1)=g(-2:0)
g(1:-2:-1)=g
b(i)=dot_product(g,g(1:-2:-1))
enddo""",
        ),
        "evaluate",
    )
    (loop,) = function.body.statements
    assignments = [
        narrow(item, Assignment) for item in narrow(loop, Loop).body.statements
    ]
    writes = [
        (index, item)
        for index, item in enumerate(assignments)
        if isinstance(item.target, Reference)
        and item.target.symbol.private_array_origin
    ]

    # The three overlapping RHS elements are all snapshotted before their
    # original private destinations are modified.
    shifted = writes[4:7]
    snapshot_ids = {narrow(item.value, Reference).symbol for _, item in shifted}
    assert len(snapshot_ids) == 3
    snapshot_positions = [
        index
        for index, item in enumerate(assignments)
        if isinstance(item.target, Reference)
        and item.target.symbol in snapshot_ids
    ]
    assert max(snapshot_positions) < min(index for index, _ in shifted)
    assert [
        narrow(
            item.target.symbol.private_array_origin, PrivateArrayOrigin
        ).element_offset
        for _, item in writes[7:11]
    ] == [3, 2, 1, 0]
    assert len(build_execution_plan(function).regions) == 1


def test_captured_sections_preserve_runtime_origins_and_constant_strides(
    tmp_path,
):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8)::g(3)",
            """do i=3,n-1
g=a(i-2:i+2:2)
b(i)=sum(g)+sum(a(i+2:i-2:-2))
enddo""",
        ),
        "evaluate",
    )
    accesses = [
        value
        for item in collect_assignments(function)
        for value in walk_expr(item.value)
        if isinstance(value, ArrayAccess)
        and value.symbol is function.parameters[0]
    ]
    assert len(accesses) == 6
    assert all(
        any(
            isinstance(value, Reference) and value.symbol.name == "i"
            for value in walk_expr(access.indices[0])
        )
        for access in accesses
    )
    build_execution_plan(function)


def test_section_bounds_cancel_once_products_with_constants_are_multiplied_out(
    tmp_path,
):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8)::g(3)",
            """do i=1,n
g=a(2*(i+1):2*i+4)
b(i)=sum(g)
enddo""",
        ),
        "evaluate",
    )
    accesses = [
        value
        for item in collect_assignments(function)
        for value in walk_expr(item.value)
        if isinstance(value, ArrayAccess)
        and value.symbol is function.parameters[0]
    ]
    assert len(accesses) == 3
    build_execution_plan(function)


def test_scalar_helper_broadcast_is_evaluated_once(tmp_path):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8)::g(3)",
            """do i=1,n
g=[1.d0,2.d0,3.d0]+twice(a(i))
b(i)=sum(g)
enddo""",
            helpers=dedent("""\
                contains
                pure function twice(x) result(value)
                real(8),intent(in)::x
                real(8)::value
                value=x+x
                end function"""),
        ),
        "evaluate",
    )
    calls = [
        item
        for item in collect_assignments(function)
        if item.location.inlined_through_chain
    ]
    assert len(calls) == 1
    broadcasts = [
        item
        for item in collect_assignments(function)
        if item.target.symbol.name.startswith("fort_broadcast")
    ]
    assert len(broadcasts) == 1
    build_execution_plan(function)


def test_constant_array_readonly_helper_forwarding_preserves_rebased_bounds(
    tmp_path,
):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8),parameter::weights(-1:1)=[1.d0,2.d0,3.d0]",
            dedent("""\
                do i=1,n
                b(i)=weight(weights)*a(i)
                enddo"""),
            helpers=dedent("""\
                contains
                pure function weight(g) result(value)
                real(8),intent(in)::g(0:2)
                real(8)::value
                value=sum(g)+g(0)+lbound(g,1)
                end function"""),
        ),
        "evaluate",
    )
    assert not any(symbol.private_array_origin for symbol in function.symbols)
    build_execution_plan(function)


@pytest.mark.parametrize(
    ("declarations", "body", "helpers", "precision", "expected"),
    [
        *[
            pytest.param(
                f"real({precision})::g(3)",
                dedent(f"""\
                    do i=1,n
                    g=a(i:i+2)
                    b(i)={expression}
                    enddo"""),
                "",
                precision,
                True,
                id=f"real_vector_reductions_retain_environment_requirement-{expression}-{precision}",
            )
            for expression in ("sum(g)", "dot_product(g,g)")
            for precision in (4, 8)
        ],
        *[
            pytest.param(
                "integer::g(3)",
                dedent(f"""\
                    g=[1,2,3]
                    b(1)={expression}"""),
                "",
                8,
                False,
                id=f"integer_vector_reductions_do_not_require_floating_environment-{expression}",
            )
            for expression in ("sum(g)", "dot_product(g,g)")
        ],
        pytest.param(
            "real(8)::g(3)",
            dedent("""\
                g=a(1:3)+1.d0
                b(1:3)=g"""),
            "",
            8,
            True,
            id="real_vector_work_without_reduction_retains_environment_contract",
        ),
        *[
            pytest.param(
                "integer::g(3)",
                dedent(f"""\
                    g={expression}
                    b(1)=g(1)"""),
                "",
                8,
                True,
                id=f"vector_math_and_float_to_integer_conversions_retain_environment_contract-{expression}",
            )
            for expression in ("sqrt(a(1:3))", "int(a(1:3))", "int(a(1))")
        ],
        pytest.param(
            "integer::g(3)",
            dedent("""\
                g=[1,2,3]+size(a)
                b(1)=g(1)"""),
            "",
            8,
            False,
            id="integer_vector_metadata_inquiries_do_not_read_real_array_values",
        ),
        *[
            pytest.param(
                "integer::g(3)",
                dedent(f"""\
                    g={expression}
                    b(1)=g(1)"""),
                dedent("""\
                    contains
                    pure function convert_value(x) result(value)
                    real(8),intent(in)::x
                    integer::value
                    value=int(sqrt(x))
                    end function"""),
                8,
                True,
                id=f"integer_vector_helper_broadcast_retains_transitive_float_environment-{expression}",
            )
            for expression in (
                "convert_value(a(1))",
                "[1,2,3]+convert_value(a(1))",
            )
        ],
        *[
            pytest.param(
                "integer::g(3)",
                dedent("""\
                    g=[1,2,3]+count_values(a,n)
                    b(1)=g(1)"""),
                dedent(f"""\
                    contains
                    pure function count_values(x,m) result(value)
                    real(8),intent(in)::x(:)
                    integer,intent(in)::m
                    integer::value,k
                    value=0
                    do k=1,m
                    {work}
                    enddo
                    end function"""),
                8,
                expected,
                id=f"integer_vector_helper_loops_carry_float_environment_of_their_bodies-{expected}",
            )
            for work, expected in [
                ("if (x(k)>0.0d0) value=value+1", True),
                ("value=value+k", False),
            ]
        ],
        *[
            pytest.param(
                "real(8)::g(3)",
                dedent(f"""\
                    g={intrinsic}(a(1:3),a(2:4))
                    b(1:3)=g"""),
                "",
                8,
                True,
                id=f"real_two_operand_vectors_and_integer_varargs_remain_supported-{intrinsic}-real",
            )
            for intrinsic in ("min", "max")
        ],
        *[
            pytest.param(
                "integer::g(3),h(3)",
                dedent(f"""\
                    g=[1,2,3]
                    h={intrinsic}(g,g+1,g+2)
                    b(1)=h(1)"""),
                "",
                8,
                False,
                id=f"real_two_operand_vectors_and_integer_varargs_remain_supported-{intrinsic}-integer",
            )
            for intrinsic in ("min", "max")
        ],
    ],
)
def test_fixed_vector_numerical_environment(
    tmp_path, declarations, body, helpers, precision, expected
):
    path = write_source(
        tmp_path, declarations, body, helpers=helpers, precision=precision
    )
    function = lower_file(path, "evaluate")
    assert function.requires_numerical_environment is expected


@pytest.mark.parametrize("precision", [4, 8])
@pytest.mark.parametrize("intrinsic", ["min", "max"])
def test_real_vector_varargs_require_proven_native_nan_ordering(
    tmp_path, precision, intrinsic
):
    with pytest.raises(
        CompilationError, match="real vector MIN/MAX supports only two operands"
    ):
        lower_file(
            write_source(
                tmp_path,
                f"real({precision})::g(3)",
                dedent(f"""\
                    g={intrinsic}(a(1:3),a(2:4),a(3:5))
                    b(1:3)=g"""),
                precision=precision,
            ),
            "evaluate",
        )


def test_existing_scalar_real_varargs_behavior_is_unchanged(tmp_path):
    function = lower_file(
        write_source(tmp_path, "", "b(1)=max(a(1),a(2),a(3))"), "evaluate"
    )
    value = narrow(function.body.statements[0], Assignment).value
    assert isinstance(value, IntrinsicCall)
    assert len(value.arguments) == 3


@pytest.mark.parametrize(
    ("declarations", "body", "reason"),
    [
        ("real(8)::g(3)", "g=a(1:n)", "constant cardinality"),
        ("real(8)::g(3)", "g=a(1:3:n)", "constant nonzero stride"),
        ("real(8)::g(3)", "g=a(1:3:0)", "constant nonzero stride"),
        ("real(8)::g(3)", "g=[1.d0,2.d0]", "extents differ"),
        ("real(8)::g(3)", "b(1)=g", "scalar assignment"),
        ("real(8)::g(3,3)", "g(:,:)=1.d0", "one varying axis"),
        ("real(8),parameter::w(2)=[1.,2.d0]", "b(1)=sum(w)", "matching kinds"),
        (
            "real(8),parameter::w(2)=[1.d0,2.d0]",
            "w(1)=3.d0",
            "assignment targets|INTENT",
        ),
        (
            "real(8),parameter::w(2)=[a(1),a(2)]",
            "b(1)=sum(w)",
            "immutable constant",
        ),
        ("real(8)::g(3)", "b(1)=sum(g,mask=.true.)", "without DIM or MASK"),
        ("real(8)::g(257)", "b(1)=sum(g)", "256-element"),
        ("integer::g(3)", "g=[1,2,3]/0", "division by zero"),
        ("integer::g(3)", "g=[1,2,3]+(1/0)", "division by zero"),
        (
            "integer::g(3)",
            "g=[2147483647,2,3]+1",
            "constant expression overflows",
        ),
    ],
)
def test_unproved_or_unbounded_vectors_remain_frontend_errors(
    tmp_path, declarations, body, reason
):
    with pytest.raises(CompilationError, match=reason):
        lower_file(write_source(tmp_path, declarations, body), "evaluate")


def test_empty_typed_vectors_and_sum_keep_positive_zero_seed(tmp_path):
    function = lower_file(
        write_source(
            tmp_path,
            "real(8),parameter::empty(-2:-3)=[real(8)::]",
            "b(1)=sum(empty)",
        ),
        "evaluate",
    )
    value = narrow(function.body.statements[0], Assignment).value
    assert value == Literal("0.0", ScalarType.REAL)


def test_omitted_reverse_bounds_retain_declared_bounds_instead_of_reversing(
    tmp_path,
):
    function = lower_file(
        write_source(tmp_path, "real(8)::g(-2:1)", "b(1)=sum(g(::-1))"),
        "evaluate",
    )
    first = narrow(function.body.statements[0], Assignment)
    assert first.value == Literal("0.0", ScalarType.REAL)
    function = lower_file(
        write_source(
            tmp_path,
            "real(8)::g(-2:1)",
            dedent("""\
                g=[1.d0,2.d0,3.d0,4.d0]
                b(1)=sum(g(:-2:-1))+sum(g(1::-1))"""),
        ),
        "evaluate",
    )
    last = narrow(function.body.statements[-1], Assignment)
    used = [
        value.symbol.private_array_origin.element_offset
        for value in walk_expr(last.value)
        if isinstance(value, Reference) and value.symbol.private_array_origin
    ]
    assert used == [0, 3]


def test_loop_around_point_of_loop_it_stands_in_is_written_out_iteration_by_iteration(
    tmp_path,
):
    weights = dedent("""\
        real(8),parameter::w(-1:1)=[0.25d0,0.5d0,0.25d0]
        integer::ii""")
    function = lower_file(
        write_source(
            tmp_path,
            weights,
            """do i=2,n-1
b(i)=0
do ii=i-1,i+1
b(i)=b(i)+w(ii-i)*a(ii)
enddo
enddo""",
        ),
        "evaluate",
    )
    (loop,) = function.body.statements

    # Wherever the point is, the loop has three iterations: none is left, and
    # each names its weight.
    assignments = [
        narrow(item, Assignment) for item in narrow(loop, Loop).body.statements
    ]
    sums = [
        item for item in assignments if isinstance(item.target, ArrayAccess)
    ][1:]
    assert [
        literal.value
        for item in sums
        for literal in walk_expr(item.value)
        if isinstance(literal, Literal) and literal.dtype is ScalarType.REAL
    ] == ["0.25e0", "0.5e0", "0.25e0"]

    # Its variable is the point and a constant.
    steps = [
        item
        for item in assignments
        if isinstance(item.target, Reference)
        and item.target.symbol.name == "ii"
    ]
    assert len(steps) == 4
    assert all(
        any(
            isinstance(part, Reference) and part.symbol.name == "i"
            for part in walk_expr(item.value)
        )
        for item in steps
    )
    assert len(build_execution_plan(function).regions) == 1

    # A point may be a multiple of the loop's variable.
    function = lower_file(
        write_source(
            tmp_path,
            weights,
            """do i=2,n/2-1
b(i)=0
do ii=2*i-1,2*i+1
b(i)=b(i)+w(ii-2*i)*a(ii)
enddo
enddo""",
        ),
        "evaluate",
    )
    (loop,) = function.body.statements
    assert not any(
        isinstance(item, Loop) for item in narrow(loop, Loop).body.statements
    )

    # A loop from a point to a bound has no such number of iterations, nor has
    # one around a variable that is no loop's.
    for body in (
        dedent("""\
            do i=2,n-1
            do ii=i,n
            b(i)=b(i)+w(ii-i)*a(ii)
            enddo
            enddo"""),
        dedent("""\
            do i=2,n-1
            do ii=origin-1,origin+1
            b(i)=b(i)+w(ii-origin)*a(ii)
            enddo
            enddo"""),
    ):
        with pytest.raises(CompilationError, match="bounded constant ranges"):
            lower_file(write_source(tmp_path, weights, body), "evaluate")
