"""
The compiler's view of fparser trees: one parser, node kinds and parts, declared
types.

Every pass reads Fortran text through ``parse_fortran``, which keeps the trees
of the texts it parsed last. The passes of a preparation each walk all the
sources of an application and most leave most sources as they are, so a pass
finds most of its trees already parsed. A tree is shared with other callers
and must not be changed.
"""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

from fparser.common.readfortran import (
    FortranReaderBase,
    FortranStringReader,
    Line,
)
from fparser.two.Fortran2003 import Program
from fparser.two.parser import ParserFactory
from fparser.two.symbol_table import SYMBOL_TABLES, SymbolTable
from fparser.two.utils import Base, walk

from compiler.ir.kinds import CHARACTER_KIND, DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.kinds import KindScope
    from compiler.ir import SourceLocation

# More trees than an application has sources, so that a pass over all of them
# does not evict the trees the next pass reads.
# A tree takes some tens of times the memory of its text.
_KEPT_TREES = 256

# The types of double precision, by the names they are declared with.
_DOUBLE = {"double precision": "real", "double complex": "complex"}


@cache
def load_parser() -> type[Program]:
    """
    Load the Fortran 2008 parser.

    It is created once: creating one registers all its syntax classes.
    """
    # Creating a parser clears fparser's symbol tables.
    with _set_symbol_tables_aside():
        return ParserFactory().create(std="f2008")


# The trees of the texts parsed last, by their text; the one used last comes
# last.
_TREES: OrderedDict[str, Program] = OrderedDict()


def parse_fortran(text: str) -> Program:
    """
    Parse free-form Fortran text into a tree, comments kept.

    The tree is shared, so it must not be changed.
    """
    tree = _TREES.get(text)
    if tree is None:
        tree = _TREES[text] = parse_fortran_once(text)
        if len(_TREES) > _KEPT_TREES:
            _TREES.popitem(last=False)
    else:
        _TREES.move_to_end(text)
    return tree


def take_fortran_tree(text: str) -> Program:
    """
    Parse free-form Fortran text into a tree for the caller alone, comments
    kept: the caller may change it.

    A tree that the text's last parse left among the shared ones is taken
    from them, which saves parsing the text again.
    """
    tree = _TREES.pop(text, None)
    return tree if tree is not None else parse_fortran_once(text)


def parse_fortran_once(text: str) -> Program:
    """
    Parse free-form Fortran text that is read once, comments kept.

    The tree takes no place among the kept trees. For a piece of a source or a
    made-up unit around an expression, whose tree nothing asks for again.
    """
    return run_parser(lambda: FortranStringReader(text, ignore_comments=False))


def run_parser(open_reader: Callable[[], FortranReaderBase]) -> Program:
    """
    Parse the text that ``open_reader``'s readers read with the process's one
    parser, as a fresh process would.

    ``open_reader`` opens a new reader of the text at each call: the text is
    read once for the routines it defines or declares, and once by the
    parser. A reference to such a routine reads as one, also where an
    intrinsic function has its name: ``scale(x)`` in a module that defines
    ``scale``. In a routine at the top level of the text, which may be cut
    from its module, so does a reference that the intrinsic function of its
    name cannot take.

    The parse leaves fparser's symbol tables as it found them, also where it
    fails. Raises ``FortranSyntaxError`` where the text is no valid Fortran.
    """
    parser = load_parser()
    routines = _find_routines_by_scope(open_reader())
    with _set_symbol_tables_aside(), _declare_names(routines):
        return parser(open_reader())


# A FUNCTION or SUBROUTINE statement, after the words before the keyword:
# ``pure real(8) function scale(x)`` gives ``scale``.
_HEADER = re.compile(r"(?:[\w*(),=:\s]*\s)?(?:function|subroutine)\s+(\w+)")

# A statement that ends a unit, a routine or an interface block: ``end``,
# ``end module flow``, ``endfunction``.
# ``end do`` and ``end type`` end constructs, which have no scope.
_END = re.compile(
    r"end\s*(?:(module|submodule|program|function|subroutine|procedure"
    r"|interface|block\s*data)\b.*)?"
)

# The statements that open a scope, with the name fparser gives it.
_MODULE = re.compile(r"module\s+(\w+)")
_SUBMODULE = re.compile(r"submodule\s*\(.*\)\s*(\w+)")
_PROGRAM = re.compile(r"program\s+(\w+)")

# The statements that open a unit or a block without a scope of its own: an
# interface block, BLOCK DATA, and the body of a separate module procedure.
_INTERFACE = re.compile(r"(?:abstract\s+)?interface\b.*")
_BLOCK_DATA = re.compile(r"block\s*data\b.*")
_MODULE_PROCEDURE = re.compile(r"module\s+procedure\b.*")

# An EXTERNAL statement: ``external :: scale, step`` declares its names.
_EXTERNAL = re.compile(r"external\b\s*(?:::)?\s*(\w+(?:\s*,\s*\w+)*)")


def _find_routines_by_scope(
    reader: FortranReaderBase,
) -> dict[tuple[str, ...], set[str]]:
    """
    Find the routines that each scope of a text defines or declares, by the
    names of the scopes from the outermost, as fparser names them.

    ``{("flow",): {"step", "scale"}, ("flow", "step"): {"inner"}}`` for a
    module ``flow`` whose routines are ``step`` and ``scale``, where ``step``
    has a routine ``inner`` of its own. A routine is declared by an interface
    body or an EXTERNAL statement.

    Empty where the statements that open and end the units, routines and
    interface blocks do not pair up, as in a main program without a PROGRAM
    statement.
    """
    # Each open unit, routine or block: the name of its scope, or None for
    # one without a scope of its own.
    open_scopes: list[str | None] = []
    routines: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for item in reader:
        if not isinstance(item, Line):
            continue

        statement = item.line.lower()
        scope = tuple(name for name in open_scopes if name is not None)
        if _END.fullmatch(statement):
            if not open_scopes:
                return {}
            open_scopes.pop()
        elif header := _HEADER.match(statement):
            routines[scope].add(header[1])
            open_scopes.append(header[1])
        elif external := _EXTERNAL.fullmatch(statement):
            routines[scope].update(re.split(r"\s*,\s*", external[1]))
        elif opened := (
            _MODULE.fullmatch(statement)
            or _SUBMODULE.fullmatch(statement)
            or _PROGRAM.fullmatch(statement)
        ):
            open_scopes.append(opened[1])
        elif (
            _INTERFACE.fullmatch(statement)
            or _BLOCK_DATA.fullmatch(statement)
            # A MODULE PROCEDURE statement inside a generic interface block
            # opens nothing.
            or _MODULE_PROCEDURE.fullmatch(statement)
            and not (open_scopes and open_scopes[-1] is None)
        ):
            open_scopes.append(None)

    return {} if open_scopes else dict(routines)


@contextmanager
def _declare_names(
    routines: Mapping[tuple[str, ...], Collection[str]],
) -> Iterator[None]:
    """
    Declare in each scope that fparser enters while the block runs the names
    it cannot read in the text: the routines that ``routines`` gives for the
    scope, by the names of the scopes from the outermost, and for a routine at
    the top level of the text, those of a host that the text leaves out.

    fparser reads a reference as one to an intrinsic function where no scope
    it stands in declares the name. Of its own, it declares the names of
    variables and of what USE statements bring, but no routines.
    """
    enter_scope = SYMBOL_TABLES.enter_scope

    def enter_declaring(name: str, node: Base | None = None) -> None:
        enter_scope(name, node)
        scope = SYMBOL_TABLES.current_scope
        assert scope is not None
        for routine in routines.get(_read_scope_names(scope), ()):
            scope.add_data_symbol(routine, "routine")

        # The compiler parses a routine of a source alone, without its module.
        if scope.parent is None and kind_of(node) in _ROUTINE_HEADERS:
            _use_left_out_host(scope)

    SYMBOL_TABLES.enter_scope = enter_declaring
    try:
        yield
    finally:
        del SYMBOL_TABLES.enter_scope


# The statements that open a routine.
_ROUTINE_HEADERS = frozenset({"Function_Stmt", "Subroutine_Stmt"})

# The name of a module that stands for a host that a text leaves out.
# The ':' keeps it apart from every Fortran name.
_LEFT_OUT_HOST = "fort:host"


def _use_left_out_host(scope: SymbolTable) -> None:
    """
    Let a scope use every name of a host that the text leaves out.

    fparser then reads a reference that the intrinsic function of its name
    cannot take, such as ``scale(x)``, as one to a routine of the host, as it
    does in a submodule, whose host is in another text.
    """
    scope.add_use_symbols(_LEFT_OUT_HOST)


def _read_scope_names(scope: SymbolTable | None) -> tuple[str, ...]:
    """
    Read the names of a scope and the scopes it stands in, from the outermost:
    ``("flow", "step")`` for a routine ``step`` of a module ``flow``.
    """
    names: list[str] = []
    while scope is not None:
        names.append(scope.name)
        scope = scope.parent
    return tuple(reversed(names))


def parse_alone[Node: Base](
    syntax: type[Node], source: str | FortranReaderBase
) -> Node:
    """
    Parse a piece of Fortran with no unit around it as the node ``syntax``,
    such as an ``Expr`` or a ``Part_Ref``, as a fresh process would.

    ``parse_alone(Expr, "min(n, 2)")`` reads the intrinsic, and
    ``parse_alone(Expr, "scale(x)")`` a reference to a routine: the intrinsic
    SCALE takes two arguments. Raises ``NoMatchError`` where the text is no
    such node.
    """
    # The syntax classes exist once a parser has been created.
    load_parser()
    with _set_symbol_tables_aside():
        # The piece stands in a scope of a host that it leaves out.
        _use_left_out_host(SYMBOL_TABLES.add(_LEFT_OUT_HOST))
        SYMBOL_TABLES.enter_scope(_LEFT_OUT_HOST)
        return syntax(source)


@contextmanager
def _set_symbol_tables_aside() -> Iterator[None]:
    """
    Give fparser empty symbol tables while the block runs, and put back the
    ones it had afterwards, also where the block raises.

    fparser keeps its symbol tables in a global of the process. They hold the
    nodes of the trees parsed, and fparser reads their declarations to tell an
    array from a function: a parse of a unit adds to the symbol table of a
    unit of the same name parsed before, where ``abs(x)`` reads as an element
    of an array ``abs`` that the earlier text declared. A parse that fails can
    leave its scope current, and a later parse then nests in it.

    The symbol tables put back may belong to another user of fparser in the
    process, in the middle of a parse of its own. fparser has no method that
    puts back symbol tables or a current scope, so this sets its attributes.
    """
    tables, scope = SYMBOL_TABLES._symbol_tables, SYMBOL_TABLES.current_scope
    SYMBOL_TABLES.clear()
    try:
        yield
    finally:
        SYMBOL_TABLES._symbol_tables = tables
        SYMBOL_TABLES._current_scope = scope


def kind_of(node: object) -> str:
    """
    Return the name of a node's syntax class, such as ``Assignment_Stmt``.
    """
    return type(node).__name__


def list_children(node: Base | Sequence[Any] | None) -> Sequence[Any]:
    """
    List a construct's statements, a statement's items, or the members of a
    tuple or list.

    Empty for anything else.
    """
    if isinstance(node, (tuple, list)):
        return node
    return getattr(node, "content", getattr(node, "items", ())) or ()


def find_part(node: Base | Sequence[Any] | None, name: str) -> Base | None:
    """Find the first child of the given kind, or None."""
    return next(
        (child for child in list_children(node) if kind_of(child) == name), None
    )


def require_part(node: Base, name: str) -> Base:
    """
    Find the first child of the given kind, for a part the grammar requires.

    Such a part is the DO statement of a DO construct; a node without it
    raises ``ValueError``. A part that may be missing (a
    ``Specification_Part``, an ``Execution_Part``) is ``find_part``'s.
    """
    part = find_part(node, name)
    if part is None:
        raise ValueError(f"A {kind_of(node)} without its {name}")
    return part


def read_assignment_target(statement: Base) -> Base:
    """Read what an assignment statement assigns: ``a(i)`` in ``a(i) = b``."""
    return statement.items[0]


def read_assignment_value(statement: Base) -> Base:
    """
    Read the expression an assignment statement assigns: ``b`` in ``a = b``.
    """
    return statement.items[2]


def read_reference_name(reference: Base) -> str:
    """
    Read the lower-case name that a reference with arguments begins with.

    ``f`` for ``f(x)`` and for ``call f(x)``; ``a`` for ``a(i)``.
    """
    return str(reference.items[0]).lower()


def read_designator(reference: Base) -> Base:
    """
    Read what a reference with arguments begins with.

    ``f`` for ``f(x)`` and for ``call f(x)``; ``o%f`` for ``call o%f(x)``.
    """
    return reference.items[0]


def list_actual_arguments(reference: Base) -> list[Base]:
    """
    List the actual arguments of a reference with arguments.

    ``[a, n=3]`` for ``call scale(a, n=3)``; ``[]`` for ``call step``.
    """
    return list(getattr(reference.items[1], "items", ()))


class KeywordArgument(NamedTuple):
    """An actual argument given by keyword: ``n=3``."""

    # The keyword, in lower case: ``n``.
    name: str

    value: Base


def read_keyword_argument(argument: Base) -> KeywordArgument | None:
    """
    Read an actual argument given by keyword.

    ``KeywordArgument("n", 3)`` for ``n=3``; None for one given by position.
    """
    # fparser reads ``f(n=3)`` as a structure constructor where it does not
    # know ``f``.
    if kind_of(argument) not in {"Actual_Arg_Spec", "Component_Spec"}:
        return None
    return KeywordArgument(str(argument.items[0]).lower(), argument.items[1])


def read_module_name(module: Base) -> str:
    """Read the lower-case name of a module: ``flow`` for ``module flow``."""
    return str(require_part(module, "Module_Stmt").items[1]).lower()


def read_access_spec(statement: Base) -> str:
    """
    Read what a PUBLIC or PRIVATE statement says: ``public`` or ``private``.
    """
    return str(statement.items[0]).lower()


def list_access_names(statement: Base) -> list[str] | None:
    """
    List the lower-case names that a PUBLIC or PRIVATE statement names.

    ``["a", "b"]`` for ``private :: a, b``; None for a bare ``private``.
    """
    named = statement.items[1]
    if named is None:
        return None

    return [
        str(item).lower() for item in walk(named) if kind_of(item) == "Name"
    ]


def list_attributes(statement: Base) -> list[str]:
    """
    List the attributes that a declaration gives, as written.

    ``["PRIVATE", "POINTER"]`` for ``procedure(shape), private, pointer :: p``.
    Reads a type declaration, a PROCEDURE statement, or a derived type's TYPE
    statement.
    """
    attributes = (
        statement.items[0]
        if kind_of(statement) == "Derived_Type_Stmt"
        else statement.items[1]
    )
    return [str(item) for item in list_children(attributes)]


def list_declared_names(statement: Base) -> list[str]:
    """
    List the lower-case names that a declaration declares.

    ``["hook"]`` for ``procedure(shape), pointer :: hook => null()``.
    Reads a PROCEDURE, EXTERNAL or INTRINSIC statement, or a derived type's
    TYPE statement.
    """
    kind = kind_of(statement)
    if kind == "Derived_Type_Stmt":
        return [str(statement.items[1]).lower()]
    if kind in {"External_Stmt", "Intrinsic_Stmt"}:
        return [str(item).lower() for item in statement.items[1].items]

    # ``hook => null()`` declares ``hook``.
    return [
        str(item if kind_of(item) == "Name" else item.items[0]).lower()
        for item in statement.items[2].items
    ]


def read_generic_name(block: Base) -> str | None:
    """
    Read the lower-case generic name of an interface block.

    ``step`` for ``interface step``; None for an abstract or nameless block,
    and for one that defines an operator or assignment, such as
    ``interface operator(+)``.
    """
    generic = require_part(block, "Interface_Stmt").items[0]
    return str(generic).lower() if kind_of(generic) == "Name" else None


def list_common_objects(statement: Base) -> list[Base]:
    """
    List the objects that a COMMON statement puts in its blocks.

    ``[t, u]`` for ``common /work/ t /more/ u``; the blocks' names are left
    out.
    """
    return [objects for _block, objects in statement.items[0]]


def read_array_specs(statement: Base) -> dict[str, Base | None]:
    """
    Read the lower-case names that a DIMENSION, ALLOCATABLE, TARGET, POINTER
    or COMMON statement names, each with the array spec it gives, or None.

    ``{"c": 4, "q": None}`` for ``common /work/ c(4), q``.
    """
    entities = (
        [
            entity
            for objects in list_common_objects(statement)
            for entity in list_children(objects)
        ]
        if kind_of(statement) == "Common_Stmt"
        else list_children(statement.items[-1])
    )
    specs: dict[str, Base | None] = {}
    for entity in entities:
        # A name alone, or a name and its array spec: in a tuple for a
        # DIMENSION statement, else in a node.
        name, spec = (
            (entity, None)
            if kind_of(entity) == "Name"
            else list_children(entity)[:2]
        )
        specs[str(name).lower()] = spec
    return specs


def get_routine_name(statement: Base) -> str:
    """
    Get a routine's lower-case name from its ``Subroutine_Stmt`` or
    ``Function_Stmt``.

    For ``subroutine Scale(arr, val)``: ``scale``.
    """
    return str(statement.items[1]).lower()


def get_header_suffix(statement: Base) -> Base | None:
    """
    Get what follows dummy arguments in a ``Subroutine_Stmt`` or
    ``Function_Stmt``.

    For ``function f(x) result(y) bind(c)``: ``result(y) bind(c)``, a
    ``Suffix``. For ``function f(x) bind(c)``: ``bind(c)``, a
    ``Language_Binding_Spec``. None where nothing follows.
    """
    return statement.items[3]


def get_result_name(statement: Base) -> str:
    """
    Get a function's lower-case result name from its ``Function_Stmt``.

    For ``function f(x) result(y)``: ``y``. Without a RESULT clause: ``f``,
    also for ``function f(x) bind(c)``.
    """
    suffix = get_header_suffix(statement)

    # Only a header with a RESULT clause has a ``Suffix``.
    if suffix is not None and kind_of(suffix) == "Suffix":
        return str(require_part(suffix, "Name")).lower()
    return get_routine_name(statement)


def has_result_clause(statement: Base) -> bool:
    """
    Tell whether a ``Function_Stmt`` has a RESULT clause.

    True for ``function f(x) result(y)``. False for ``function f(x)`` and
    ``function f(x) bind(c)``, where ``f`` holds the result.
    """
    # Fortran forbids ``result(f)`` in ``function f``.
    return get_result_name(statement) != get_routine_name(statement)


def read_item_span(node: Base) -> tuple[int, int]:
    """
    Read the first and last source line of a statement or comment.

    They are the ``item.span`` of a node that was read from a reader. A
    construct has no lines of its own (``procedures.read_line_span`` finds them
    from its statements), nor does a node made from a string: both raise
    ``ValueError``.
    """
    if node.item is None:
        raise ValueError(
            f"A {kind_of(node)} that was not read from a source has no source lines"
        )
    return node.item.span


def walk_ancestors(node: Base) -> Iterator[Base]:
    """Walk what a node stands in, from its parent out to the whole tree."""
    while getattr(node, "parent", None) is not None:
        node = node.parent
        yield node


def find_statement_of(node: Base) -> Base:
    """
    Find the statement a node stands in, or is.

    A statement is what was read from source lines of its own. The statement
    after the condition of an IF statement has none: its statement is the IF
    statement. A node that stands in no such statement raises ``ValueError``.
    """
    while getattr(node, "item", None) is None:
        if node.parent is None:
            raise ValueError(
                f"A {kind_of(node)} that stands in no statement read from a source"
            )

        node = node.parent
    return node


def is_inside(node: Base, kinds: Collection[str], top: Base) -> bool:
    """
    Tell whether ``node`` stands in a construct of one of ``kinds`` below
    ``top``.
    """
    above = node.parent
    while above is not None and above is not top:
        if kind_of(above) in kinds:
            return True

        above = above.parent
    return False


def find_index_of(nodes: Sequence[Base], node: Base) -> int:
    """
    Find where ``node`` itself stands among ``nodes``.

    Nodes of equal text are equal, and may stand before it. A node that is not
    among them raises ``ValueError``.
    """
    for index, item in enumerate(nodes):
        if item is node:
            return index
    raise ValueError(f"The {kind_of(node)} is not among the nodes")


def read_intrinsic_type_spec(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> tuple[str, int]:
    """
    Read the type and kind that an ``Intrinsic_Type_Spec`` declares.

    ``integer`` gives ``("integer", 4)`` and ``real(8)`` gives ``("real", 8)``,
    as does DOUBLE PRECISION.

    The kind selector is evaluated by ``kinds`` (a scope's ``KindScope``); one
    that cannot be evaluated raises ``CompilationError`` at ``location``.
    Without a selector the kind is the default kind. The selector of a
    CHARACTER gives its length, and its kind only where it names one.
    """
    base = str(spec.items[0]).lower()
    if base in _DOUBLE:
        return _DOUBLE[base], DOUBLE_KIND

    kind = find_kind_selector(spec)
    if kind is None:
        return base, CHARACTER_KIND if base == "character" else DEFAULT_KIND
    return base, kinds.evaluate_constant(kind, location)


def find_kind_selector(spec: Base) -> Base | None:
    """
    Find the expression that selects the kind of an ``Intrinsic_Type_Spec``.

    For ``real(wp)`` and ``real(kind=wp)`` it is ``wp``. Returns None where
    the type spec declares the default kind.

    The selector of a CHARACTER gives its length, and its kind only where it
    names one: ``character(10)`` and ``character*10`` are of the default kind.
    """
    selector = spec.items[1]
    if selector is None or kind_of(selector) == "Length_Selector":
        return None
    return selector.items[1]


def read_header_prefix(header: Base) -> Base | None:
    """
    Read the words that a routine's header has before FUNCTION or SUBROUTINE.

    ``pure elemental`` of ``pure elemental function f(x)``; None without them.
    """
    return header.items[0]


def is_declared_pure(routine: Base) -> bool:
    """
    Tell whether a routine's header says that it is PURE.

    It says so in that word, or as an ELEMENTAL routine that is not IMPURE:
    ``elemental function f(x)`` does, ``impure elemental function f(x)`` does
    not, and a main program does not either.
    """
    header = find_part(routine, "Subroutine_Stmt") or find_part(
        routine, "Function_Stmt"
    )
    if header is None:
        return False

    prefixes = {
        str(prefix).lower()
        for prefix in list_children(read_header_prefix(header))
    }
    return "impure" not in prefixes and bool(prefixes & {"pure", "elemental"})


# The literal constants that may give their kind: ``1_ik``, ``0.0_wp``,
# ``.true._lk`` and ``ck_'a'``.
_KINDED_LITERALS = frozenset(
    {
        "Int_Literal_Constant",
        "Signed_Int_Literal_Constant",
        "Real_Literal_Constant",
        "Signed_Real_Literal_Constant",
        "Logical_Literal_Constant",
        "Char_Literal_Constant",
    }
)


def read_literal_kind(node: Base) -> str | None:
    """
    Read the kind that a literal constant gives itself, as written.

    ``wp`` of ``0.0_wp`` and ``8`` of ``1_8``; None for ``1.0d0``, and for a
    node that is no literal constant with a kind.
    """
    if kind_of(node) not in _KINDED_LITERALS:
        return None
    return node.items[1]


def read_label(statement: Base) -> int | None:
    """
    Read the label of a statement: ``10`` of ``10 continue``; None for one
    without a label.
    """
    return getattr(getattr(statement, "item", None), "label", None)


def read_construct_name(statement: Base) -> str | None:
    """
    Read the name that a statement gives the construct it opens: ``inner`` of
    ``inner: do j = 1, n``; None for one that gives none.
    """
    return getattr(getattr(statement, "item", None), "name", None)
