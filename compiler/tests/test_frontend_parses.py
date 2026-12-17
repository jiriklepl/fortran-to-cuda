"""
Each parse that the compiler makes stands alone: it reads the declarations a
fresh process would, keeps none of its own in fparser's symbol tables, and
leaves those of other users of fparser as it found them.
"""

from __future__ import annotations

import gc
import pickle
import subprocess
import sys
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from textwrap import dedent, indent

import pytest
from fparser.two.Fortran2003 import Expr, Program
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import FortranSyntaxError, walk

from compiler.frontend import lower_file, syntax
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.syntax import (
    kind_of,
    load_parser,
    parse_alone,
    parse_fortran,
    parse_fortran_once,
    read_reference_name,
    take_fortran_tree,
)
from compiler.ir import CompilationError
from compiler.ir.nodes import IntrinsicCall, walk_expr, walk_read_expressions
from compiler.resident.forms import parse_strict_form
from compiler.resident.specialize import Conditions
from compiler.scopes.resident_entries import export_resident_entries

ROOT = Path(__file__).resolve().parents[2]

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

# A text of a module of that name that lowers, which calls the intrinsic.
LOWERED = """module m
implicit none
contains
subroutine s(x)
real, intent(inout) :: x(:)
integer :: i
do i = 1, 10
x(i) = abs(x(i))
end do
end subroutine
end module
"""

# Parses and lowers a file in a process of its own, and writes the tree's text
# and the IR of routine `s` to its output.
FRESH_PROCESS = dedent("""\
    import pickle, sys
    from pathlib import Path
    from compiler.frontend import lower_file
    from compiler.frontend.syntax import parse_fortran_once
    path = Path(sys.argv[1])
    tree = parse_fortran_once(path.read_text())
    sys.stdout.buffer.write(pickle.dumps((repr(tree), lower_file(path, "s"))))
    """)


def _write_source(module: str, statements: str, declarations: str) -> str:
    """
    Write a module whose routine `step` runs `statements` over an array `a`.

    Each line starts in column 7, so the text reads in free and in fixed form.
    """
    return indent(
        dedent(f"""\
            module {module}
            implicit none
            contains
            subroutine step(a)
            real(8), intent(inout) :: a(:)
            integer :: i
            {declarations}
            do i = 1, 10
            {statements}
            end do
            end subroutine
            end module
            """),
        " " * 6,
    )


def _write_calling_min(module: str) -> str:
    """Write a module whose routine `step` calls the intrinsic `min`."""
    return _write_source(module, "a(i) = min(a(i), 1d0)", "")


# A module that declares a variable named as an intrinsic function, and that
# fparser fails to parse: it reads `scale` as the intrinsic, which takes two
# arguments.
FAILING = _write_source("failing", "a(i) = scale(a(i))", "real(8) :: sum")

# A module that calls the intrinsic of that name.
SUMMING = _write_source("summing", "a(i) = sum(a)", "")

# A function named like the intrinsic SCALE, which takes two arguments where
# this one takes one.
SCALE = dedent("""\
    pure real(8) function scale(x)
    real(8), intent(in) :: x
    scale = 2 * x
    end function
    """)


def _write_scaling_source(module: str, place: str) -> str:
    """
    Write a module whose routine `step` calls the intrinsic `min` and the
    module's own function `scale`.

    `scale` is written after the line `place`: `contains` puts it before
    `step`, `end subroutine` after it.
    """
    source = _write_source(module, "a(i) = scale(min(a(i), 1d0))", "")
    line = " " * 6 + place + "\n"
    return source.replace(line, line + indent(SCALE, " " * 6))


def _list_intrinsics(tree: Program) -> list[str]:
    return [
        read_reference_name(node)
        for node in walk(tree)
        if kind_of(node) == "Intrinsic_Function_Reference"
    ]


def _read_with_parse_fortran(text: str, directory: Path) -> list[str]:
    return _list_intrinsics(parse_fortran(text))


def _read_with_take_fortran_tree(text: str, directory: Path) -> list[str]:
    return _list_intrinsics(take_fortran_tree(text))


def _read_with_parse_fortran_once(text: str, directory: Path) -> list[str]:
    return _list_intrinsics(parse_fortran_once(text))


def _read_in_fixed_form(text: str, directory: Path) -> list[str]:
    path = directory / "source.f"
    path.write_text(text)
    return _list_intrinsics(SourceInputs([path]).parse(path))


def _read_with_lowering(text: str, directory: Path) -> list[str]:
    path = directory / "source.f90"
    path.write_text(text)
    return [
        node.name
        for expression in walk_read_expressions(lower_file(path, "step").body)
        for node in walk_expr(expression)
        if isinstance(node, IntrinsicCall)
    ]


# Each path that parses a source, as a function of the source's text and of a
# directory for its file, which gives the intrinsic functions the source calls.
_Read = Callable[[str, Path], list[str]]
PATHS = [
    pytest.param(_read_with_parse_fortran, id="parse_fortran"),
    pytest.param(_read_with_take_fortran_tree, id="take_fortran_tree"),
    pytest.param(_read_with_parse_fortran_once, id="parse_fortran_once"),
    pytest.param(_read_in_fixed_form, id="fixed_form"),
    pytest.param(_read_with_lowering, id="lowering"),
]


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


@pytest.mark.parametrize("read", PATHS)
def test_parse_beside_library_reads_as_fresh_process(
    read: _Read, library_scope: SymbolTable, tmp_path: Path
):
    # A text that no other path has parsed, so that none keeps its tree.
    module = "calling" + read.__name__
    assert read(_write_calling_min(module), tmp_path) == ["min"]

    assert SYMBOL_TABLES.current_scope is library_scope
    assert SYMBOL_TABLES.lookup("library_unit") is library_scope
    with pytest.raises(KeyError):
        SYMBOL_TABLES.lookup(module)


@pytest.mark.parametrize("place", ["contains", "end subroutine"])
@pytest.mark.parametrize("read", PATHS)
def test_own_function_named_like_intrinsic_is_no_intrinsic(
    read: _Read, place: str, tmp_path: Path
):
    # A text that no other path has parsed, so that none keeps its tree.
    module = "scaling" + read.__name__
    assert read(_write_scaling_source(module, place), tmp_path) == ["min"]


def test_routine_cut_from_its_module_reads_module_function():
    # The compiler parses a routine of a source alone, without the module
    # that defines `scale`.
    routine = dedent("""\
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(min(a(1), 1d0))
        end subroutine
        """)
    assert _list_intrinsics(parse_fortran_once(routine)) == ["min"]


def test_piece_alone_reads_module_function():
    assert _list_intrinsics(parse_alone(Expr, "scale(min(x, 1d0))")) == ["min"]


def test_function_inside_routine_hides_intrinsic_there_only():
    text = dedent("""\
        module nesting
        implicit none
        contains
        subroutine outer(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(a(1))
        contains
        pure real(8) function scale(x)
        real(8), intent(in) :: x
        scale = 2 * x
        end function
        end subroutine
        subroutine other(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(a(1), 2)
        end subroutine
        end module
        """)
    assert _list_intrinsics(parse_fortran_once(text)) == ["scale"]


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param(
            dedent("""\
                interface
                pure real(8) function scale(x)
                real(8), intent(in) :: x
                end function
                end interface"""),
            id="interface_body",
        ),
        pytest.param("external :: scale", id="external"),
    ],
)
def test_declared_routine_named_like_intrinsic_is_no_intrinsic(
    declaration: str,
):
    # Without IMPLICIT NONE, so that an EXTERNAL statement gives `scale` no
    # type.
    text = dedent("""\
        module declaring
        contains
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        {declaration}
        a(1) = scale(min(a(1), 1d0))
        end subroutine
        end module
        """).replace("{declaration}", declaration)
    assert _list_intrinsics(parse_fortran_once(text)) == ["min"]


@pytest.mark.parametrize("read", PATHS)
def test_failed_parse_leaves_library_scope(
    read: _Read, library_scope: SymbolTable, tmp_path: Path
):
    with pytest.raises((FortranSyntaxError, CompilationError)):
        read(FAILING, tmp_path)

    assert SYMBOL_TABLES.current_scope is library_scope
    with pytest.raises(KeyError):
        SYMBOL_TABLES.lookup("failing")


@pytest.mark.parametrize("read", PATHS)
def test_parse_after_failed_one_reads_intrinsic(read: _Read, tmp_path: Path):
    scope = SYMBOL_TABLES.current_scope
    with pytest.raises((FortranSyntaxError, CompilationError)):
        read(FAILING, tmp_path)

    assert SYMBOL_TABLES.current_scope is scope
    assert _read_with_parse_fortran_once(SUMMING, tmp_path) == ["sum"]


def test_conditions_beside_library_read_as_fresh_process(
    library_scope: SymbolTable,
):
    conditions = Conditions(["min(rows, 2) > 0"], {})
    assert conditions.names == {"rows"}

    assert SYMBOL_TABLES.current_scope is library_scope


def test_strict_form_beside_library_reads_as_fresh_process(
    library_scope: SymbolTable,
):
    form = parse_strict_form("2*rows - 1")
    assert form is not None
    assert (form.terms, form.constant) == ({"rows": 2}, -1)

    assert SYMBOL_TABLES.current_scope is library_scope


# A module whose nests the export rewrites through parses of pieces of
# Fortran: a MIN of three operands is taken one operand after another, and a
# whole section in a loop becomes a loop over its elements.
EXPORTED = """module exported
implicit none
contains
subroutine s(a, b, c, n)
real(8), intent(inout) :: a(:), b(:, :)
real(8), intent(in) :: c(:, :)
integer, intent(in) :: n
integer :: i
do i = 1, n
a(i) = min(a(i), 1d0, 2d0) + ubound(a, 1)
end do
do i = 1, n
b(:, i) = min(c(:, i), 1d0)
end do
end subroutine
end module
"""


def _export_entries(source: Path, directory: Path) -> dict[str, str]:
    """Export the entries of `s` of a source; return their files' texts."""
    export_resident_entries([source], ["exported::s"], directory)
    return {path.name: path.read_text() for path in directory.glob("*.f90")}


def test_export_beside_library_reads_as_fresh_process(
    library_scope: SymbolTable, tmp_path: Path
):
    source = tmp_path / "exported.f90"
    source.write_text(EXPORTED)

    # The library's unit declares the inquiries that the pieces call too.
    for name in ("size", "lbound", "ubound"):
        library_scope.add_data_symbol(name, "integer")
    beside = _export_entries(source, tmp_path / "beside")
    assert beside
    assert SYMBOL_TABLES.current_scope is library_scope

    SYMBOL_TABLES.clear()
    assert _export_entries(source, tmp_path / "alone") == beside


def test_parse_does_not_read_declarations_of_earlier_one():
    alone = _list_intrinsics(parse_fortran_once(CALLING))
    assert alone == ["abs"]

    assert _list_intrinsics(parse_fortran_once(SHADOWING)) == []
    assert _list_intrinsics(parse_fortran_once(CALLING)) == alone


def test_lowering_again_leaves_no_symbol_table_of_module(tmp_path: Path):
    source = tmp_path / "lowered.f90"
    source.write_text(_write_calling_min("lowered"))
    for _ in range(3):
        lower_file(source, "step")
        with pytest.raises(KeyError):
            SYMBOL_TABLES.lookup("lowered")


def test_module_of_reused_name_reads_as_in_fresh_process(tmp_path: Path):
    source = tmp_path / "lowered.f90"
    source.write_text(LOWERED)
    fresh = subprocess.run(
        [sys.executable, "-c", FRESH_PROCESS, str(source)],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=60,
    )
    tree, function = pickle.loads(fresh.stdout)

    parse_fortran_once(SHADOWING)
    assert repr(parse_fortran_once(LOWERED)) == tree

    parse_fortran_once(SHADOWING)
    assert lower_file(source, "s") == function


def test_trees_that_cache_lets_go_are_collectable(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(syntax, "_TREES", OrderedDict())
    monkeypatch.setattr(syntax, "_KEPT_TREES", 2)
    trees = [
        weakref.ref(parse_fortran(_write_calling_min(f"kept_{index}")))
        for index in range(5)
    ]

    gc.collect()
    alive = [tree() is not None for tree in trees]
    assert alive == [False, False, False, True, True]
