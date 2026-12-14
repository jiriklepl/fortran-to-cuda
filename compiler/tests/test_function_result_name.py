"""
The result of a function has the name in the RESULT clause of its header, and
without that clause the name of the function.
`bind(c)` in the header does not change that.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Function_Stmt
from fparser.two.utils import walk

from compiler.frontend import discover_file, lower_file
from compiler.frontend.syntax import parse_fortran, read_result_name
from compiler.ir import CompilationError


class Header(NamedTuple):
    """What follows `function f(i)` in a header, and the result it gives."""

    suffix: str
    result: str


# The headers that give the result the name of the function.
BIND_ALONE = (
    Header("bind(c)", "f"),
    Header("bind(c, name='x')", "f"),
    Header("bind(c, name=label)", "f"),
)

HEADERS = (
    Header("", "f"),
    Header("result(r)", "r"),
    Header("result(r) bind(c)", "r"),
    Header("bind(c) result(r)", "r"),
    *BIND_ALONE,
)

each_header = pytest.mark.parametrize(
    "header", HEADERS, ids=lambda header: header.suffix or "no suffix"
)
each_bind_alone = pytest.mark.parametrize(
    "header", BIND_ALONE, ids=lambda header: header.suffix
)


@each_header
def test_the_header_gives_the_name_of_the_result(header: Header) -> None:
    tree = parse_fortran(
        dedent(f"""\
            REAL(8) FUNCTION F(I) {header.suffix.upper()}
            END FUNCTION
            """)
    )
    (statement,) = walk(tree, Function_Stmt)
    assert read_result_name(statement) == header.result


def write_called_function(tmp_path: Path, header: Header) -> Path:
    """
    Write a file where the subroutine `entry` calls the function `f` through
    the subroutine `middle`, and the subroutine `alone` does not call it.
    """
    path = tmp_path / "example.f90"
    path.write_text(
        dedent(f"""\
            module example
            character(*), parameter :: label = 'x'
            contains
            subroutine entry(a)
                real(8), intent(out) :: a(:)
                call middle(a)
            end subroutine
            subroutine middle(a)
                real(8), intent(out) :: a(:)
                a(1) = f(1)
            end subroutine
            subroutine alone(a)
                real(8), intent(out) :: a(:)
                a(1) = 1
            end subroutine
            pure real(8) function f(i) {header.suffix}
                integer, intent(in) :: i
                {header.result} = i
            end function
            end module
            """)
    )
    return path


each_bind = pytest.mark.parametrize(
    "header",
    [header for header in HEADERS if "bind" in header.suffix],
    ids=lambda header: header.suffix,
)


@each_bind
def test_lowering_rejects_a_helper_with_bind(
    tmp_path: Path, header: Header
) -> None:
    path = write_called_function(tmp_path, header)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")
    assert failure.value.message == "BIND function suffixes are unsupported"

    # The line of the header of `f`, and the calls that lead there.
    assert failure.value.location.line == 16
    assert failure.value.location.call_stack == (
        f"entry at {path}:6 -> middle",
        f"middle at {path}:10 -> f",
    )


@each_bind
def test_discovery_reports_only_the_callers_of_a_helper_with_bind(
    tmp_path: Path, header: Header
) -> None:
    candidates = {
        candidate.name: candidate
        for candidate in discover_file(write_called_function(tmp_path, header))
    }
    assert not candidates["entry"].lowerable
    assert "BIND function suffixes are unsupported" in (
        candidates["entry"].reason or ""
    )
    assert candidates["alone"].lowerable
