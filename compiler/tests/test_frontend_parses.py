"""
Each parse of a text stands alone: it neither reads nor keeps what earlier
parses left in fparser's symbol tables.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator
from pathlib import Path

import pytest
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import walk

from compiler.frontend import lower_file
from compiler.frontend.syntax import kind_of, load_parser, parse_fortran_once

# A module that declares an array named as an intrinsic function.
SHADOWING = """module m
implicit none
real :: abs(10)
contains
subroutine s(x)
real :: x
x = abs(1)
end subroutine
end module
"""

# Another text of a module of that name, which calls the intrinsic.
CALLING = """module m
implicit none
contains
subroutine s(x)
real :: x
x = abs(x)
end subroutine
end module
"""


@pytest.fixture
def library_scope() -> Iterator[SymbolTable]:
    """
    Leave a scope current in fparser's symbol tables, with `min` declared in
    it, as another user of fparser in the process would in the middle of a
    parse of its own.
    """
    SYMBOL_TABLES.enter_scope("library_unit")
    scope = SYMBOL_TABLES.current_scope
    scope.add_data_symbol("min", "real")
    yield scope
    SYMBOL_TABLES.clear()


def test_creating_parser_keeps_library_scope(library_scope: SymbolTable):
    load_parser.cache_clear()
    load_parser()

    assert SYMBOL_TABLES.current_scope is library_scope
    assert SYMBOL_TABLES.lookup("library_unit") is library_scope


def _references(text: str) -> list[str]:
    return [
        kind_of(node)
        for node in walk(parse_fortran_once(text))
        if kind_of(node) in {"Part_Ref", "Intrinsic_Function_Reference"}
    ]


def test_a_parse_does_not_read_the_declarations_of_an_earlier_one():
    alone = _references(CALLING)
    assert alone == ["Intrinsic_Function_Reference"]

    assert _references(SHADOWING) == ["Part_Ref"]
    assert _references(CALLING) == alone


def test_a_parse_keeps_no_tree_alive():
    trees = [
        weakref.ref(
            parse_fortran_once(CALLING.replace("module m", f"module m{n}"))
        )
        for n in range(20)
    ]
    gc.collect()
    assert not any(tree() for tree in trees)
    assert not SYMBOL_TABLES._symbol_tables


def test_lowering_a_file_again_keeps_nothing_of_the_last_lowering(
    tmp_path: Path,
):
    source = tmp_path / "step.f90"
    source.write_text(
        """module m
contains
subroutine step(a)
real, intent(inout) :: a(:)
integer :: i
do i = 1, 10
a(i) = a(i) + 1
end do
end subroutine
end module
"""
    )
    for _ in range(5):
        lower_file(source, "step")
    assert not SYMBOL_TABLES._symbol_tables
