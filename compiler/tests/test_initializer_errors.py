"""
Check that an error in the Initializer of a Constant names the Inlined-through
chain when a Helper declares the Constant.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.frontend import lower_file
from compiler.ir import CompilationError, SourceLocation
from compiler.tests.test_inlining_limits import find_line


def write_source(path: Path, declarations: str, function: str = "") -> None:
    """
    Write a module where `entry` calls `helper`, which has `declarations`.

    For `real(8), parameter :: h = missing`:

    module example
    contains
    subroutine entry(a)
        real(8), intent(inout) :: a(:)
        call helper(a)
    end subroutine entry
    subroutine helper(a)
        real(8), intent(inout) :: a(:)
        real(8), parameter :: h = missing
    end subroutine helper
    end module example

    `function` goes after `helper`, such as a function that an Initializer
    calls.
    """
    source = dedent("""\
        module example
        contains
        subroutine entry(a)
            real(8), intent(inout) :: a(:)
            call helper(a)
        end subroutine entry
        subroutine helper(a)
            real(8), intent(inout) :: a(:)
            {declarations}
        end subroutine helper
        {function}
        end module example
        """)
    path.write_text(source.format(declarations=declarations, function=function))


def format_call(path: Path, caller: str, statement: str, callee: str) -> str:
    """
    Format one call of an Inlined-through chain, as an error names it.

    For `entry` calling `helper` with the `statement` on line 5:
    `entry at example.f90:5 -> helper`.
    """
    return f"{caller} at {path}:{find_line(path, statement)} -> {callee}"


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (
            "real(8), parameter :: h = missing",
            "unknown or undeclared variable missing",
        ),
        (
            "real(8), parameter :: h = (/ 1.0d0, 2.0d0 /)",
            "scalar PARAMETER initializer requires a scalar expression",
        ),
        (
            "real(8), parameter :: c(2) = (/ 1.0d0, 2.0d0, 3.0d0 /)",
            "PARAMETER vector initializer extent differs from its declaration",
        ),
        (
            "real(8), parameter :: c(2) = (/ a(1), 2.0d0 /)",
            "PARAMETER vector requires immutable constant expressions",
        ),
        (
            "real(8), parameter :: c(2) = (/ .true., .false. /)",
            "constant initialization requires compatible logical or numeric types",
        ),
    ],
)
def test_initializer_error_names_the_inlined_through_chain(
    tmp_path: Path, declaration: str, message: str
) -> None:
    path = tmp_path / "example.f90"
    write_source(path, declaration)

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert failure.value.message == message
    assert failure.value.location == SourceLocation(
        str(path),
        find_line(path, declaration),
        (format_call(path, "entry", "call helper(a)", "helper"),),
    )


# The declarations of `helper` in the next two tests: the Initializer of the
# Constant `h` calls the function `f`.
# `q` is there because the parser reads `f()` and `f(1.0d0)` in an
# Initializer as a derived type value, which the compiler does not support.
DECLARATIONS_CALLING_F = dedent("""\
    real(8), parameter :: q = 1.0d0
    real(8), parameter :: h = f(q)""")


def test_non_pure_function_in_an_initializer_names_the_inlined_through_chain(
    tmp_path: Path,
) -> None:
    path = tmp_path / "example.f90"
    function = dedent("""\
        real(8) function f(x)
            real(8), intent(in) :: x
            f = x
        end function f""")
    write_source(path, DECLARATIONS_CALLING_F, function)

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert failure.value.message == "numerical helper functions must be PURE"
    assert failure.value.location == SourceLocation(
        str(path),
        find_line(path, "real(8), parameter :: h = f(q)"),
        (format_call(path, "entry", "call helper(a)", "helper"),),
    )


def test_declaration_error_in_f_names_the_whole_inlined_through_chain(
    tmp_path: Path,
) -> None:
    path = tmp_path / "example.f90"
    function = dedent("""\
        pure real(8) function f(x)
            real(8), intent(in) :: x
            character :: s
            f = x
        end function f""")
    write_source(path, DECLARATIONS_CALLING_F, function)

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    assert failure.value.message == (
        "only default INTEGER, LOGICAL, and REAL kinds 4 and 8 are supported"
    )
    assert failure.value.location == SourceLocation(
        str(path),
        find_line(path, "character :: s"),
        (
            format_call(path, "entry", "call helper(a)", "helper"),
            format_call(path, "helper", "real(8), parameter :: h = f(q)", "f"),
        ),
    )
