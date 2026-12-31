"""
Each parse that the compiler makes stands alone: it reads the declarations a
fresh process would, keeps none of its own in fparser's symbol tables, and
leaves those of other users of fparser as it found them. It reads no file that
an INCLUDE line names.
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
from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import Block_Nonlabel_Do_Construct, Expr
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend import lower_file, syntax
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.syntax import (
    get_reference_name,
    kind_of,
    load_parser,
    parse_alone,
    parse_fortran,
    parse_fortran_once,
    take_fortran_tree,
)
from compiler.ir import CompilationError
from compiler.ir.nodes import IntrinsicCall, walk_expr, walk_read_expressions
from compiler.resident.forms import parse_strict_form
from compiler.resident.specialize import Conditions
from compiler.scopes.resident_entries import export_resident_entries

pytestmark = pytest.mark.usefixtures("parse_anew")

ROOT = Path(__file__).resolve().parents[2]

# A module that declares an array named as an intrinsic function.
SHADOWING = dedent("""\
    module m
    implicit none
    real :: abs(10)
    contains
    subroutine s(x)
    real :: x
    x = abs(1)
    end subroutine
    end module
    """)

# Another text of a module of that name, which calls the intrinsic.
CALLING = dedent("""\
    module m
    implicit none
    contains
    subroutine s(x)
    real :: x
    x = abs(x)
    end subroutine
    end module
    """)

# A text of a module of that name that lowers, which calls the intrinsic.
LOWERED = dedent("""\
    module m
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
    """)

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


# Where each line of a text starts, so that it reads in free and in fixed form.
_COLUMN_7 = " " * 6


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
        _COLUMN_7,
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


def _write_scaling_source(module: str, after_line: str) -> str:
    """
    Write a module whose routine `step` calls the intrinsic `min` and the
    module's own function `scale`, written after the line `after_line`.

    `contains` puts `scale` before `step`, `end subroutine` after it.
    """
    source = _write_source(module, "a(i) = scale(min(a(i), 1d0))", "")
    line = _COLUMN_7 + after_line + "\n"
    return source.replace(line, line + indent(SCALE, _COLUMN_7))


def _write_scaling_module(header: str) -> str:
    """
    Write a module whose routine `step` calls the intrinsic `min` and the
    module's own function `scale`, whose header is `header`.
    """
    return dedent(f"""\
        module scaling
        implicit none
        contains
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(min(a(1), 1d0))
        end subroutine
        {header}
        real(8), intent(in) :: x
        scale = 2 * x
        end function
        end module
        """)


def _list_intrinsics(tree: Base) -> list[str]:
    return [
        get_reference_name(node)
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
READERS: dict[str, _Read] = {
    "parse_fortran": _read_with_parse_fortran,
    "take_fortran_tree": _read_with_take_fortran_tree,
    "parse_fortran_once": _read_with_parse_fortran_once,
    "fixed_form": _read_in_fixed_form,
    "lowering": _read_with_lowering,
}
PATHS = [pytest.param(read, id=name) for name, read in READERS.items()]


@pytest.fixture
def library_scope() -> Iterator[SymbolTable]:
    """
    Leave a scope current in fparser's symbol tables, with `min` declared in
    it, as another user of fparser in the process would in the middle of a
    parse of its own.
    """
    SYMBOL_TABLES.enter_scope("library_unit")
    scope = SYMBOL_TABLES.current_scope
    assert scope is not None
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


def _write_declaring_source(declaration: str) -> str:
    # Without IMPLICIT NONE, so that an EXTERNAL statement gives `scale` no
    # type.
    return dedent("""\
        module declaring
        contains
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        {declaration}
        a(1) = scale(min(a(1), 1d0))
        end subroutine
        end module
        """).format(declaration=declaration)


@pytest.mark.parametrize(
    ("read", "text"),
    [
        # A text that no other path has parsed, so that none keeps its tree.
        *[
            pytest.param(
                read,
                _write_scaling_source("scaling" + read.__name__, after_line),
                id=f"own_function_named_like_intrinsic_is_no_intrinsic-{name}-{after_line}",
            )
            for name, read in READERS.items()
            for after_line in ("contains", "end subroutine")
        ],
        *[
            pytest.param(
                _read_with_parse_fortran,
                _write_declaring_source(declaration),
                id=f"declared_routine_named_like_intrinsic_is_no_intrinsic-{name}",
            )
            for name, declaration in {
                "interface_body": dedent("""\
                    interface
                    pure real(8) function scale(x)
                    real(8), intent(in) :: x
                    end function
                    end interface"""),
                "external": "external :: scale",
                "procedure_pointer": "procedure(unary), pointer :: scale => null()",
                "procedure_pointer_of_type": "procedure(type(vector(3))), pointer :: scale",
            }.items()
        ],
    ],
)
def test_routine_named_like_intrinsic_is_no_intrinsic(
    read: _Read, text: str, tmp_path: Path
):
    assert read(text, tmp_path) == ["min"]


@pytest.mark.parametrize(
    ("header", "intrinsics"),
    [
        ("pure real(kind(1.d0)) function scale(x)", ["min", "kind"]),
        ("real*8 function scale(x)", ["min"]),
        ("pure double precision function scale(x)", ["min"]),
        ("real(8)function scale(x)", ["min"]),
    ],
)
def test_function_of_any_header_is_no_intrinsic(
    header: str, intrinsics: list[str]
):
    text = _write_scaling_module(header)
    assert _list_intrinsics(parse_fortran(text)) == intrinsics


@pytest.mark.parametrize(
    "after",
    [
        pytest.param(
            dedent("""\
                module labels
                contains
                character(len=2+1) function label(n)
                integer, intent(in) :: n
                label = "abc"
                end function
                end module
                """),
            id="length_expression",
        ),
        pytest.param(
            dedent("""\
                module ends
                contains
                subroutine count_ends(n)
                integer, intent(out) :: n
                integer :: endfunction
                endfunction = 1
                n = endfunction
                end subroutine
                end module
                """),
            id="variable_named_like_end",
        ),
        pytest.param(
            dedent("""\
                module counts
                contains
                subroutine count_interfaces(n)
                integer, intent(out) :: n
                integer :: interface_count
                interface_count = 1
                n = interface_count
                end subroutine
                end module
                """),
            id="variable_named_like_interface",
        ),
        pytest.param(
            dedent("""\
                module printing
                type point
                integer :: k
                end type
                interface write(formatted)
                module procedure write_point
                end interface write(formatted)
                contains
                subroutine write_point(p, unit, iotype, vlist, iostat, iomsg)
                class(point), intent(in) :: p
                integer, intent(in) :: unit
                character(*), intent(in) :: iotype
                integer, intent(in) :: vlist(:)
                integer, intent(out) :: iostat
                character(*), intent(inout) :: iomsg
                iostat = 0
                end subroutine
                end module
                """),
            id="interface_of_input_output",
        ),
        pytest.param(
            dedent("""\
                module points
                type point
                integer :: k
                end type
                end module
                """),
            id="type_definition",
        ),
        pytest.param(
            dedent("""\
                module blocks
                contains
                subroutine count_once(n)
                integer, intent(out) :: n
                block
                integer :: k
                k = 1
                n = k
                end block
                end subroutine
                end module
                """),
            id="block_construct",
        ),
    ],
)
def test_units_after_module_keep_its_function(after: str):
    text = _write_scaling_module("pure real(8) function scale(x)") + after
    assert _list_intrinsics(parse_fortran(text)) == ["min"]


def test_main_program_without_program_statement_reads_own_function():
    text = f"""implicit none
real(8) :: y(1)
y(1) = scale(min(y(1), 1d0))
contains
{SCALE}end
"""
    assert _list_intrinsics(parse_fortran(text)) == ["min"]


def test_main_program_that_begins_with_interface_block_reads_its_function():
    text = dedent("""\
        interface
        function scale(x)
        real, intent(in) :: x
        real :: scale
        end function
        end interface
        print *, scale(min(1.0, 2.0))
        end
        """)
    assert _list_intrinsics(parse_fortran(text)) == ["min"]


@pytest.mark.parametrize(
    "program",
    [
        pytest.param("k = 1\nend\ninclude 'a.inc'\n", id="include after"),
        pytest.param("include 'a.inc'\nend\n", id="include and end"),
        pytest.param("end\n", id="end alone"),
        pytest.param("end program\n", id="end program alone"),
        pytest.param("end program p\n", id="named end alone"),
    ],
)
def test_module_beside_unnamed_main_program_calls_its_own_function(
    program: str,
):
    module = _write_scaling_module("pure real(8) function scale(x)")
    assert _list_intrinsics(parse_fortran(program + module)) == ["min"]
    assert _list_intrinsics(parse_fortran(module + program)) == ["min"]


@pytest.mark.parametrize(
    "text", ["J0(x) function value", "J0(x)function value"]
)
def test_literal_that_reads_like_header_opens_no_function(text: str):
    program = dedent(f"""\
        program p
        write (*, *) '{text}'
        end program
        """)
    module = _write_scaling_module("pure real(8) function scale(x)")
    assert _list_intrinsics(parse_fortran(program + module)) == ["min"]


def test_routine_cut_from_module_reads_module_function():
    # The compiler parses a routine of a source alone, without the module
    # that defines `scale`.
    routine = dedent("""\
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(min(a(1), 1d0))
        end subroutine
        """)
    assert _list_intrinsics(parse_fortran_once(routine)) == ["min"]


def test_routine_of_whole_source_reads_intrinsic():
    # Fortran reads `scale` as the intrinsic in an external subroutine that
    # declares no other.
    routine = dedent("""\
        subroutine external_step(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(a(1))
        end subroutine
        """)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(routine)


@pytest.mark.parametrize(
    ("node_class", "piece"),
    [
        pytest.param(Expr, "scale(min(x, 1d0))", id="expression"),
        pytest.param(
            Block_Nonlabel_Do_Construct,
            FortranStringReader(
                dedent("""\
                    do i = 1, 10
                    a(i) = scale(min(a(i), 1d0))
                    end do
                    """)
            ),
            id="loop",
        ),
    ],
)
def test_piece_alone_reads_module_function(
    node_class: type[Base], piece: str | FortranStringReader
):
    assert _list_intrinsics(parse_alone(node_class, piece)) == ["min"]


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
    assert _list_intrinsics(parse_fortran(text)) == ["scale"]


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(
            dedent("""\
                block
                external :: scale
                end block"""),
            id="block_construct",
        ),
        pytest.param(
            dedent("""\
                type, abstract :: shape
                contains
                procedure(unary), deferred :: scale
                end type"""),
            id="type_definition",
        ),
    ],
)
def test_declaration_inside_block_leaves_intrinsic_outside(block: str):
    text = dedent("""\
        module blocks
        contains
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        {block}
        a(1) = scale(a(1), 2)
        end subroutine
        end module
        """).format(block=block)
    assert _list_intrinsics(parse_fortran(text)) == ["scale"]


def test_generic_interface_takes_what_intrinsic_cannot():
    # The generic interface extends the intrinsic: `scale(a(1), 2)` is the
    # intrinsic, and `scale(a(1))` the module's function.
    text = dedent("""\
        module generic
        implicit none
        interface scale
        module procedure scale_one
        end interface
        contains
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        a(1) = scale(a(1)) + scale(a(1), 2)
        end subroutine
        {scale_one}end module
        """).format(scale_one=SCALE.replace("scale", "scale_one"))
    assert _list_intrinsics(parse_fortran(text)) == ["scale"]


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
EXPORTED = dedent("""\
    module exported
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
    """)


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


# A module that includes the file `x.inc` among its routines, in a form that
# reads as fixed and as free form.
INCLUDING = indent(
    dedent("""\
        module including
        implicit none
        contains
        include 'x.inc'
        subroutine step(a)
        real(8), intent(inout) :: a(:)
        a(1) = 1
        end subroutine
        end module
        """),
    " " * 6,
)

# The routine `extra`, which `x.inc` would add to `INCLUDING`.
INCLUDED = dedent("""\
    subroutine extra(a)
    real(8), intent(inout) :: a(:)
    a(1) = 2
    end subroutine
    """)


def _write_including_source(directory: Path, suffix: str) -> Path:
    """
    Write `INCLUDING` as a source in a folder of `directory`, with `x.inc`
    both next to it and in `directory`.
    """
    source = directory / "sources" / f"including{suffix}"
    source.parent.mkdir()
    source.write_text(INCLUDING)
    for folder in (directory, source.parent):
        (folder / "x.inc").write_text(INCLUDED)
    return source


def _parse_text(source: Path) -> Base:
    return parse_fortran_once(source.read_text())


def _parse_configured_source(source: Path) -> Base:
    return SourceInputs([source]).parse(source)


@pytest.mark.parametrize(
    ("parse", "suffix"),
    [
        pytest.param(_parse_text, ".f90", id="text"),
        pytest.param(_parse_configured_source, ".f90", id="free_form"),
        pytest.param(_parse_configured_source, ".f", id="fixed_form"),
    ],
)
def test_parse_keeps_include_line(
    parse: Callable[[Path], Base],
    suffix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = _write_including_source(tmp_path, suffix)
    monkeypatch.chdir(tmp_path)

    tree = parse(source.resolve())

    assert [
        str(node)
        for node in walk(tree)
        if kind_of(node) in {"Include_Stmt", "Subroutine_Stmt"}
    ] == ["INCLUDE 'x.inc'", "SUBROUTINE step(a)"]


def test_lowering_reads_no_included_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = _write_including_source(tmp_path, ".f90")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(CompilationError, match="Include_Stmt"):
        lower_file(source, "step")
    with pytest.raises(CompilationError, match="not found"):
        lower_file(source, "extra")


def test_units_around_unnamed_main_program_are_kept():
    text = dedent("""\
        ! first
        module m
        end module
        ! second
        ! third
        use m
        integer :: k
        k = 1
        end
        subroutine after()
        end subroutine
        ! last
        """)
    tree = parse_fortran(text)
    assert [kind_of(unit) for unit in tree.content] == [
        "Comment",
        "Module",
        "Main_Program0",
        "Subroutine_Subprogram",
        "Comment",
    ]
    assert "! second\n! third\n" in str(tree)


def test_include_line_that_opens_unnamed_main_program_belongs_to_it():
    text = dedent("""\
        module m
        end module
        include 'declarations.inc'
        w = 1
        end
        """)
    _module, program = parse_fortran(text).content
    assert kind_of(program) == "Main_Program0"
    assert "INCLUDE 'declarations.inc'" in str(program)


@pytest.mark.parametrize(
    "text",
    [
        dedent("""\
            module m
            end module
            k = = 1
            end
            """),
        dedent("""\
            k = 1
            end
            module m
            integer ::
            end module
            """),
        dedent("""\
            module m
            integer ::
            end module
            k = 1
            end
            """),
        dedent("""\
            k = 1
            end
            k = 2
            end
            """),
    ],
    ids=["in program", "after program", "before program", "second program"],
)
def test_error_around_unnamed_main_program_is_reported(text):
    with pytest.raises(FortranSyntaxError):
        parse_fortran(text)


@pytest.mark.parametrize("text", ["", "! only\n! comments\n"])
def test_text_without_program_units_has_only_its_comments(text):
    tree = parse_fortran(text)
    assert [str(node) for node in tree.content] == text.splitlines()
