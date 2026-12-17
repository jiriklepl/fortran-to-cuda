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

from collections import OrderedDict
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

from fparser.common.readfortran import FortranReaderBase, FortranStringReader
from fparser.two.Fortran2003 import Program
from fparser.two.parser import ParserFactory
from fparser.two.symbol_table import SYMBOL_TABLES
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
    return run_parser(FortranStringReader(text, ignore_comments=False))


def run_parser(reader: FortranReaderBase) -> Program:
    """
    Parse what ``reader`` reads with the process's one parser, as a fresh
    process would.

    The parse leaves fparser's symbol tables as it found them, also where it
    fails. Raises ``FortranSyntaxError`` where the text is no valid Fortran.
    """
    parser = load_parser()
    with _set_symbol_tables_aside():
        return parser(reader)


def parse_alone[Node: Base](
    syntax: type[Node], source: str | FortranReaderBase
) -> Node:
    """
    Parse a piece of Fortran with no unit around it as the node ``syntax``,
    such as an ``Expr`` or a ``Part_Ref``, as a fresh process would.

    ``parse_alone(Expr, "min(n, 2)")`` reads the intrinsic. Raises
    ``NoMatchError`` where the text is no such node.
    """
    # The syntax classes exist once a parser has been created.
    load_parser()
    with _set_symbol_tables_aside():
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
    Reads a type declaration, a PROCEDURE, EXTERNAL or INTRINSIC statement, or
    a derived type's TYPE statement.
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


def list_constant_names(statement: Base) -> list[str]:
    """
    List the lower-case names of the named constants that a PARAMETER
    statement defines: ``["m"]`` for ``parameter (m = n + 1)``.
    """
    _keyword, definitions = statement.items
    return [
        str(require_part(definition, "Name")).lower()
        for definition in list_children(definitions)
    ]


def list_entity_names(statement: Base) -> list[str]:
    """
    List the lower-case names that the list of an attribute statement holds
    as names alone, such as SAVE, BIND, VOLATILE or INTENT.

    ``["a"]`` for ``save :: a, /work/``: the name of a COMMON block names no
    variable.
    """
    return [
        str(item).lower()
        for item in list_children(statement.items[-1])
        if kind_of(item) == "Name"
    ]


def list_equivalence_objects(statement: Base) -> list[Base]:
    """
    List the objects that an EQUIVALENCE statement makes share storage:
    ``[u, t(1), v, w]`` for ``equivalence (u, t(1)), (v, w)``, in order.
    """
    _keyword, sets = statement.items
    return [
        item
        for equivalence in list_children(sets)
        for item in (
            equivalence.items[0],
            *list_children(equivalence.items[1]),
        )
    ]


class NamelistGroup(NamedTuple):
    """A group of a NAMELIST statement and the nodes of its objects."""

    name: str
    objects: list[Base]


def list_namelist_groups(statement: Base) -> list[NamelistGroup]:
    """
    List the groups of a NAMELIST statement: ``settings`` with ``k`` and
    ``x`` for ``namelist /settings/ k, x``.
    """
    return [
        NamelistGroup(str(group).lower(), list(list_children(objects)))
        for group, objects in statement.items
    ]


class EntryNames(NamedTuple):
    """
    The lower-case names that an ENTRY statement gives: ``e``, ``["b"]`` and
    ``z`` for ``entry e(b) result(z)``.
    """

    name: str
    dummy_arguments: list[str]

    # None without a RESULT clause.
    result: str | None


def read_entry_names(statement: Base) -> EntryNames:
    """Read the names that an ENTRY statement gives (see ``EntryNames``)."""
    name, dummies, suffix = statement.items
    return EntryNames(
        str(name).lower(),
        [str(item).lower() for item in list_children(dummies)],
        str(require_part(suffix, "Name")).lower()
        if kind_of(suffix) == "Suffix"
        else None,
    )


def list_enumerators(definition: Base) -> list[str]:
    """
    List the lower-case names of the enumerators of an ENUM definition:
    ``["red", "green"]`` for ``enumerator :: red = 1, green``.
    """
    found: list[str] = []
    for statement in list_children(definition):
        if kind_of(statement) != "Enumerator_Def_Stmt":
            continue

        _keyword, listed = statement.items
        enumerators = (
            list_children(listed)
            if kind_of(listed) == "Enumerator_List"
            else [listed]
        )

        # An enumerator with a value is its name, ``=`` and the value.
        found += [
            str(
                require_part(item, "Name")
                if kind_of(item) == "Enumerator"
                else item
            ).lower()
            for item in enumerators
        ]
    return found


def list_data_objects(statement: Base) -> list[Base]:
    """
    List the objects that a DATA statement gives values, those of its implied
    DO loops too: ``k`` and ``b(i)`` for
    ``data k /n/, (b(i), i = 1, n) /n*1.0/``.
    """
    objects = [
        item
        for data_set in list_children(statement)
        for item in list_children(data_set.data_stmt_object_list)
    ]
    found: list[Base] = []
    while objects:
        item = objects.pop(0)
        if kind_of(item) == "Data_Implied_Do":
            objects[:0] = list_children(item.data_i_do_object_list)
        else:
            found.append(item)
    return found


def list_dummy_argument_names(statement: Base) -> list[str]:
    """
    List the lower-case names of the **Dummy arguments** that a
    ``Subroutine_Stmt`` or ``Function_Stmt`` gives: ``["arr", "val"]`` for
    ``subroutine scale(Arr, val)``.
    """
    return [str(item).lower() for item in list_children(statement.items[2])]


def list_written_in(node: Base) -> Iterator[Base]:
    """
    List the functions and subroutines written in a module or a routine,
    after its CONTAINS.
    """
    for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part"):
        for item in list_children(find_part(node, part)):
            if kind_of(item) in {
                "Function_Subprogram",
                "Subroutine_Subprogram",
            }:
                yield item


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
