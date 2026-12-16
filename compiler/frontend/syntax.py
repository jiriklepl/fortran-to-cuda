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
from functools import cache
from typing import TYPE_CHECKING, Any

from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import Program
from fparser.two.parser import ParserFactory
from fparser.two.utils import Base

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
    return load_parser()(FortranStringReader(text, ignore_comments=False))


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
