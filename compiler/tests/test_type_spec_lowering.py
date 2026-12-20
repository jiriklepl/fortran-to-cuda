"""
Lowering transforms Fortran types into their compiler representations.
This happens in several places:
    1. Variable declaration
    integer :: x

    2. Function return type
    real(8) function foo(i)
        ...
    end function foo

    3. Array constructor type
    a(1:2) = [real(4) :: 1, 2]

We test both success and failure of these transformations.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.analysis.semantics import check_expression_type
from compiler.frontend import lower_file
from compiler.ir import (
    Assignment,
    CompilationError,
    FunctionIR,
    Literal,
    ScalarType,
    format_ir,
)
from compiler.tests.ir_support import narrow
from compiler.tests.test_discovery import write_module
from compiler.tests.test_frontend import write_source_file


@dataclass(frozen=True)
class Rejected:
    """The compiler rejects the type with this error message."""

    message: str


INTEGER, LOGICAL, REAL32, REAL = (
    ScalarType.INTEGER,
    ScalarType.LOGICAL,
    ScalarType.REAL32,
    ScalarType.REAL,
)

# Raised by `convert_type_spec`, which reads the type in a declaration, a
# function result and an array constructor.
NOT_A_SUPPORTED_TYPE = Rejected(
    "only default INTEGER, LOGICAL, and REAL kinds 4 and 8 are supported"
)

# Raised by `KindScope.resolve_real_type`, which `convert_type_spec` uses for
# the kind of a REAL.
NOT_A_REAL_KIND = Rejected(
    "unsupported REAL kind 16; supported kinds are 4 and 8"
)

UNKNOWN_IK = Rejected("unresolved INTEGER kind parameter ik")

NOT_A_LOGICAL_ELEMENT = Rejected(
    "typed array constructor of type LOGICAL cannot convert an element of type INTEGER"
)


class Row(NamedTuple):
    """
    A Fortran type spec, and what each place gives for it:
    a scalar type, or a rejection.
    """

    type_spec: str
    declaration: ScalarType | Rejected
    function_result: ScalarType | Rejected
    array_constructor: ScalarType | Rejected


# `write_source_file` puts every test's routines in a module that declares
# `integer, parameter :: knd = kind(1.0d0)`.
# `1.0d0` is a double precision literal, whose kind is 8,
# so there `real(knd)` means `real(8)`.
TYPES = [
    Row("integer(4)", INTEGER, INTEGER, INTEGER),
    Row("integer(kind=4)", INTEGER, INTEGER, INTEGER),
    Row("integer*4", INTEGER, INTEGER, INTEGER),
    Row("integer(ik)", UNKNOWN_IK, UNKNOWN_IK, UNKNOWN_IK),
    Row("logical(kind=4)", LOGICAL, LOGICAL, NOT_A_LOGICAL_ELEMENT),
    Row(
        "logical(1)",
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
    ),
    Row("integer", INTEGER, INTEGER, INTEGER),
    Row(
        "integer(8)",
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
    ),
    # The constructor accepts LOGICAL, but its elements `1, 2` cannot become
    # LOGICAL.
    Row(
        "logical",
        LOGICAL,
        LOGICAL,
        NOT_A_LOGICAL_ELEMENT,
    ),
    Row(
        "logical(4)",
        LOGICAL,
        LOGICAL,
        NOT_A_LOGICAL_ELEMENT,
    ),
    Row("real", REAL32, REAL32, REAL32),
    Row("real(4)", REAL32, REAL32, REAL32),
    Row("real(8)", REAL, REAL, REAL),
    Row("real(kind=8)", REAL, REAL, REAL),
    Row("real(knd)", REAL, REAL, REAL),
    Row("real*8", REAL, REAL, REAL),
    Row("double precision", REAL, REAL, REAL),
    Row(
        "complex",
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
        NOT_A_SUPPORTED_TYPE,
    ),
    Row("real(16)", NOT_A_REAL_KIND, NOT_A_REAL_KIND, NOT_A_REAL_KIND),
    # A derived type, which the module never defines.
    # `convert_type_spec` rejects it without looking the type up.
    # A function header rejects it earlier, as a word it does not allow before
    # FUNCTION.
    Row(
        "type(pair)",
        NOT_A_SUPPORTED_TYPE,
        Rejected("unsupported subroutine prefix PURE TYPE(pair)"),
        NOT_A_SUPPORTED_TYPE,
    ),
]


class Source(NamedTuple):
    """Tested Fortran source code."""

    # There may be multiple routines in the source
    routines: str

    # The line that writes the type; an error about the type points to it.
    type_line: str


def write_declaration_source(type_spec: str) -> Source:
    """
    Write an entry routine that declares a local scalar of type `type_spec`.

    For `real(8)`:

    subroutine entry(a)
        real(8), intent(out) :: a(:)
        real(8) :: x
        a(1) = 1
    end subroutine entry
    """
    type_line = f"{type_spec} :: x"
    routines = dedent(f"""\
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        {type_line}
        a(1) = 1
        end subroutine entry
        """)

    return Source(routines, type_line)


def write_function_result_source(type_spec: str) -> Source:
    """
    Write a helper function with `type_spec` return type and
    an entry routine calling the helper.

    We need an entry routine because lowering reads a helper only
    when it inlines a call to it.

    For `real(8)`:

    pure real(8) function f(i)
        integer, intent(in) :: i
        f = 1
    end function f
    subroutine entry(a)
        real(8), intent(out) :: a(:)
        logical :: flag
        a(1) = f(1)
    end subroutine entry
    """
    header = f"pure {type_spec} function f(i)"

    # Lowering rejects assigning a number to a LOGICAL or a LOGICAL to a number,
    # so a LOGICAL `f` is set to `.true.` and its result goes to `flag`.
    logical = type_spec.startswith("logical")
    value, target = (".true.", "flag") if logical else ("1", "a(1)")

    routines = dedent(f"""\
        {header}
        integer, intent(in) :: i
        f = {value}
        end function f
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        logical :: flag
        {target} = f(1)
        end subroutine entry
        """)

    return Source(routines, header)


def write_array_constructor_source(type_spec: str) -> Source:
    """
    Write an entry routine that assigns a two-element array
    constructed with `type_spec` array constructor.

    For `real(4)`:

    subroutine entry(a)
        real(8), intent(out) :: a(:)
        a(1:2) = [real(4) :: 1, 2]
    end subroutine entry
    """
    # Fortran names a derived type in a constructor as `[pair :: ...]`,
    # without TYPE( ).
    constructor_type_spec = (
        type_spec.removeprefix("type(").removesuffix(")")
        if type_spec.startswith("type(")
        else type_spec
    )

    # The elements must not already have the constructor's type.
    # Otherwise the row passes even when lowering ignores the type the
    # constructor names.
    # Therefore we assign real values if the `type_spec` is integer.
    elements = "1.5, 2.5" if type_spec.startswith("integer") else "1, 2"
    type_line = f"a(1:2) = [{constructor_type_spec} :: {elements}]"
    routines = dedent(f"""\
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        {type_line}
        end subroutine entry
        """)

    return Source(routines, type_line)


def find_symbol_type(function: FunctionIR, name: str) -> ScalarType:
    """
    Find the scalar type of the symbol `name` in the lowered entry.

    For example, if the entry declares `real(8) :: x`, the type of `x` is REAL.
    """
    return next(
        symbol.dtype for symbol in function.symbols if symbol.name == name
    )


def find_first_assigned_value_type(function: FunctionIR) -> ScalarType:
    """
    Find the scalar type of the value the entry's first statement assigns.

    For an array constructor, that is the type the constructor gives its
    elements.
    """
    first = function.body.statements[0]

    # If lowering no longer starts with the first element's assignment,
    # fail with the lowered entry to look at.
    assert isinstance(first, Assignment), format_ir(function)
    return check_expression_type(first.value, first.location)


@dataclass(frozen=True)
class Place:
    """One place where lowering reads a type."""

    # E.g. "declaration".
    name: str

    # Reads, from a row of TYPES, the result expected in this place.
    get_expected: Callable[[Row], ScalarType | Rejected]

    # Writes Fortran that uses a type spec in this place.
    write_source: Callable[[str], Source]

    # Finds, in the lowered entry, the scalar type that this place gave.
    find_scalar_type: Callable[[FunctionIR], ScalarType]

    def __str__(self) -> str:
        return self.name


DECLARATION = Place(
    name="declaration",
    get_expected=lambda row: row.declaration,
    write_source=write_declaration_source,
    find_scalar_type=lambda function: find_symbol_type(function, "x"),
)

# Lowering inlines `f` into the entry; its result becomes a symbol named `f`.
FUNCTION_RESULT = Place(
    name="function_result",
    get_expected=lambda row: row.function_result,
    write_source=write_function_result_source,
    find_scalar_type=lambda function: find_symbol_type(function, "f"),
)
ARRAY_CONSTRUCTOR = Place(
    name="array_constructor",
    get_expected=lambda row: row.array_constructor,
    write_source=write_array_constructor_source,
    find_scalar_type=find_first_assigned_value_type,
)
PLACES = (DECLARATION, FUNCTION_RESULT, ARRAY_CONSTRUCTOR)


def make_cases_expecting(outcome: type) -> list:
    """
    Make the test cases whose expected result is an instance of `outcome`.

    For `ScalarType`, one case is `real(8)` in a declaration, which expects
    REAL.
    Its id is `declaration-real(8)`.
    """
    return [
        pytest.param(
            place,
            row.type_spec,
            place.get_expected(row),
            id=f"{place}-{row.type_spec}",
        )
        for row in TYPES
        for place in PLACES
        if isinstance(place.get_expected(row), outcome)
    ]


@pytest.mark.parametrize(
    ("place", "type_spec", "expected"), make_cases_expecting(ScalarType)
)
def test_accepted_type_gives_expected_scalar_type(
    tmp_path: Path, place: Place, type_spec: str, expected: ScalarType
) -> None:
    source = place.write_source(type_spec)
    assert (
        place.find_scalar_type(
            lower_file(write_source_file(tmp_path, source.routines), "entry")
        )
        is expected
    )


@pytest.mark.parametrize(
    ("place", "type_spec", "expected"),
    [
        # Unpacks rejected combinations
        *make_cases_expecting(Rejected),
        # Add another param:
        # A function header with no type,
        # and no declaration of the result in the body
        pytest.param(
            FUNCTION_RESULT,
            "",
            Rejected("function result requires an explicit scalar declaration"),
            id="function_result-untyped",
        ),
    ],
)
def test_rejected_type_raises_expected_message(
    tmp_path: Path, place: Place, type_spec: str, expected: Rejected
) -> None:
    source = place.write_source(type_spec)
    path = write_source_file(tmp_path, source.routines)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")
    assert failure.value.message == expected.message
    assert failure.value.location is not None
    assert (
        failure.value.location.file_line.line
        == path.read_text().splitlines().index(source.type_line) + 1
    )


@pytest.mark.parametrize(
    ("specification", "kind", "expected"),
    [
        ("", "4", ScalarType.REAL32),
        ("", "8", ScalarType.REAL),
        ("integer,parameter::knd=kind(1.0)", "knd", ScalarType.REAL32),
        (
            "integer,parameter::precision=kind(1.0d0), wp=precision",
            "wp",
            ScalarType.REAL,
        ),
        (
            "use, intrinsic::iso_fortran_env, only: wp=>real64",
            "wp",
            ScalarType.REAL,
        ),
        (
            "use, intrinsic::iso_c_binding, only: wp=>c_float",
            "wp",
            ScalarType.REAL32,
        ),
        # An ONLY list may bring one constant under two names.
        (
            "use, intrinsic::iso_fortran_env, only: real64, wp=>real64",
            "real64",
            ScalarType.REAL,
        ),
        (
            "use, intrinsic::iso_fortran_env, only: real64, wp=>real64",
            "wp",
            ScalarType.REAL,
        ),
        (
            "use, intrinsic::iso_fortran_env, real64=>real32",
            "real64",
            ScalarType.REAL32,
        ),
    ],
)
def test_real_precision_comes_from_declarations(
    tmp_path, specification, kind, expected
):
    # USE precedes IMPLICIT NONE; PARAMETER follows it in ordinary source.
    path = tmp_path / "kinds.f90"
    path.write_text(
        dedent(f"""\
            module precision_case
            {specification}
            contains
            subroutine advance(a)
            real({kind}),intent(out)::a(:)
            a(1)=0.25_{kind}
            end subroutine
            end module
            """)
    )
    function = lower_file(path, "advance")
    assert function.parameters[0].dtype is expected
    first = narrow(function.body.statements[0], Assignment)
    assert narrow(first.value, Literal).dtype is expected


@pytest.mark.parametrize(
    ("specification", "selector", "message"),
    [
        ("", "knd", "unresolved INTEGER kind parameter knd"),
        ("integer,parameter::wp=16", "wp", "unsupported REAL kind 16"),
        (
            "integer,parameter::wp=unknown",
            "wp",
            "unresolved INTEGER kind parameter unknown",
        ),
        ("integer,parameter::wp=other,other=wp", "wp", "cyclic kind parameter"),
        ("real::wp", "wp", "unresolved INTEGER kind parameter wp"),
        # Without ONLY, a renamed constant is not there under its own name.
        (
            "use, intrinsic::iso_fortran_env, wp=>real64",
            "real64",
            "unresolved INTEGER kind parameter real64",
        ),
    ],
)
def test_unresolved_or_unsupported_kind_is_never_assumed_double(
    tmp_path, specification, selector, message
):
    path = tmp_path / "kinds.f90"
    path.write_text(
        dedent(f"""\
            module example
            {specification}
            contains
            subroutine entry(a)
            real({selector})::a(:)
            a(1)=1
            end subroutine
            end module
            """)
    )
    with pytest.raises(CompilationError, match=message):
        lower_file(path, "entry")


@pytest.mark.parametrize(
    ("specification", "declaration", "expected"),
    [
        ("", "integer(4)", ScalarType.INTEGER),
        ("", "integer(kind=4)", ScalarType.INTEGER),
        ("", "integer*4", ScalarType.INTEGER),
        ("integer,parameter::ik=kind(1)", "integer(ik)", ScalarType.INTEGER),
        (
            "use, intrinsic::iso_fortran_env, only: int32",
            "integer(kind=int32)",
            ScalarType.INTEGER,
        ),
        ("", "logical(4)", ScalarType.LOGICAL),
        ("", "logical(kind=4)", ScalarType.LOGICAL),
    ],
)
def test_integer_and_logical_selectors_of_default_kind_are_accepted(
    tmp_path, specification, declaration, expected
):
    source = write_module(
        tmp_path,
        dedent("""
            subroutine entry(a,x)
            real(8),intent(out)::a(:)
            {declaration},intent(in)::x
            a(1)=0.25d0
            end subroutine
            """).format(declaration=declaration),
        specification,
    )
    assert lower_file(source, "entry").parameters[1].dtype is expected


@pytest.mark.parametrize(
    ("specification", "declaration", "message"),
    [
        (
            "",
            "integer(8)",
            "only default INTEGER, LOGICAL, and REAL kinds 4 and 8",
        ),
        (
            "use, intrinsic::iso_fortran_env, only: int64",
            "integer(int64)",
            "only default INTEGER",
        ),
        ("", "logical(1)", "only default INTEGER"),
        ("", "integer(ik)", "unresolved INTEGER kind parameter ik"),
    ],
)
def test_integer_and_logical_of_other_kinds_are_refused(
    tmp_path, specification, declaration, message
):
    source = write_module(
        tmp_path,
        dedent("""
            subroutine entry(a,x)
            real(8),intent(out)::a(:)
            {declaration},intent(in)::x
            a(1)=0.25d0
            end subroutine
            """).format(declaration=declaration),
        specification,
    )
    with pytest.raises(CompilationError, match=message):
        lower_file(source, "entry")


def test_default_kind_selectors_type_results_locals_and_constructors(tmp_path):
    source = write_module(
        tmp_path,
        dedent("""
            pure integer(4) function twice(k)
            integer(kind=4),intent(in)::k
            twice=2*k
            end function
            subroutine entry(a,n)
            real(8),intent(out)::a(:)
            integer,intent(in)::n
            integer(4)::i
            integer(kind=4)::w(2)
            w=[integer(4)::1,2]
            do i=1,n
            a(i)=twice(i)+w(2)
            end do
            end subroutine
            """),
    )
    function = lower_file(source, "entry")
    assert {
        symbol.dtype
        for symbol in function.symbols
        if not symbol.rank and symbol.name.startswith("w_")
    } == {ScalarType.INTEGER}
    assert any(
        symbol.name == "i" and symbol.dtype is ScalarType.INTEGER
        for symbol in function.symbols
    )


def test_kind_scope_is_restored_after_inlining(tmp_path):
    source = write_module(
        tmp_path,
        dedent("""
            subroutine helper(a)
            integer,parameter::wp=4
            real(4),intent(out)::a(:)
            a(1)=0.25_wp
            end subroutine
            subroutine entry(a,b)
            integer,parameter::wp=8
            real(4),intent(out)::a(:)
            real(8),intent(out)::b(:)
            call helper(a)
            b(1)=0.25_wp
            end subroutine
            """),
    )
    function = lower_file(source, "entry")
    assert [
        narrow(narrow(stmt, Assignment).value, Literal).dtype
        for stmt in function.body.statements
    ] == [
        ScalarType.REAL32,
        ScalarType.REAL,
    ]
