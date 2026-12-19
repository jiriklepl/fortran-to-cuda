"""
The routines of a source, and what the passes read of their trees and write into
their text.

Each function takes a parsed tree (see ``compiler.frontend.syntax``) or the
lines of the text it was parsed from; none changes a tree.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import Any, NamedTuple, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    Module_Routine_Stmt,
    Separate_Module_Subprogram,
    find_part,
    get_designator,
    get_keyword_argument,
    get_module_name,
    get_result_name,
    get_routine_name,
    get_submodule_names,
    is_separate_module_procedure,
    join_module_routine,
    kind_of,
    list_actual_arguments,
    list_children,
    list_dummy_argument_names,
    list_written_in,
    parse_fortran,
    require_part,
    walk_ancestors,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    find_closing_parenthesis,
    find_top_level_parts,
    make_margin,
    wrap_statement,
)


class Place(TypedDict):
    """
    What the record of a pass is about: a statement or a construct of a
    routine, by its first line.
    """

    procedure: str
    line: int


class Kept(Place):
    """What a pass leaves as it is, and why."""

    reason: str


# The most elements of an array that a pass writes element by element: a small
# matrix, or a few sums at once.
SMALL_ARRAY_ELEMENTS = 16


INPUT_OUTPUT_STATEMENTS = frozenset(
    {
        "Read_Stmt",
        "Write_Stmt",
        "Print_Stmt",
        "Open_Stmt",
        "Close_Stmt",
        "Inquire_Stmt",
        "Backspace_Stmt",
        "Endfile_Stmt",
        "Rewind_Stmt",
        "Flush_Stmt",
        "Wait_Stmt",
    }
)


def read_constant_bounds(
    text: str | None,
) -> tuple[tuple[int, int], ...] | None:
    """
    Read the bounds of an array declared with integer literals, per axis.

    ``text`` is what ``Declaration.bounds`` holds. For ``2,0:3`` the bounds are
    ``((1, 2), (0, 3))``. Returns None for any other declaration, such as ``n``
    or ``:``, and for a scalar.
    """
    bounds: list[tuple[int, int]] = []
    for axis in (text or ":").split(","):
        lower, colon, upper = axis.partition(":")
        lower, upper = (lower, upper) if colon else ("1", lower)
        if not INTEGER_LITERAL.match(
            lower.strip()
        ) or not INTEGER_LITERAL.match(upper.strip()):
            return None

        bounds.append((int(lower), int(upper)))
    return tuple(bounds)


class Declaration(NamedTuple):
    """
    What a type declaration says of one entity.

    ``attributes`` is the text of its attributes in lower case, without
    DIMENSION; ``bounds`` the text of its array bounds without spaces, None
    for a scalar.

    For ``a`` of ``real, allocatable :: a(n, n)``: ``REAL``, ``allocatable``,
    ``n,n`` and False.
    """

    dtype: str
    attributes: str
    bounds: str | None
    initialized: bool


def is_derived_array_of_rank_one(declaration: Declaration) -> bool:
    """
    Tell whether a declaration declares a rank-one array of a derived type that
    is not polymorphic.

    ``type(point) :: points(:)`` does; ``class(point) :: points(:)`` does not,
    nor does ``type(point) :: grid(:, :)``.
    """
    return (
        normalize(declaration.dtype).startswith("type(")
        and declaration.bounds is not None
        and len(find_top_level_parts(declaration.bounds, ",")) == 1
    )


def normalize(node: Base | str) -> str:
    """
    Write a node's text without spaces and in lower case.

    Equal Fortran gives equal text: ``A( i, J )`` becomes ``a(i,j)``.
    """
    return re.sub(r"\s+", "", str(node)).lower()


def collapse_blanks(node: Base | str) -> str:
    """
    Write a node's text with one space wherever it has blanks or a line ends.
    """
    return " ".join(str(node).split())


def find_line_span(node: Base) -> tuple[int, int] | None:
    """
    Find the first and last source line of a statement, construct or part.

    Returns None for a part of nothing but comments.
    """
    item = getattr(node, "item", None)
    if item is not None:
        return item.span

    spans = [
        span
        for span in (
            find_line_span(child)
            for child in node.content
            if kind_of(child) != "Comment"
        )
        if span is not None
    ]

    # A part that holds nothing but comments has no statement to place it by.
    return (
        (min(first for first, _ in spans), max(last for _, last in spans))
        if spans
        else None
    )


def read_line_span(node: Base) -> tuple[int, int]:
    """
    Read the first and last source line of a statement or construct.

    Raises ``ValueError`` for a part of nothing but comments.
    """
    span = find_line_span(node)
    if span is None:
        raise ValueError(
            f"A {kind_of(node)} of nothing but comments has no source lines"
        )
    return span


def list_names_in(node: Any) -> list[str]:
    """
    List the lower-case names in ``node``, in source order.

    The fields selected from them are left out: ``Obj(i) % Field(j)`` gives
    ``obj``, ``i`` and ``j``.
    """
    if node is None or isinstance(node, str):
        return []
    if isinstance(node, tuple | list):
        # The control of a DO loop holds its variable and its limits in a tuple
        # and a list.
        return [name for item in node for name in list_names_in(item)]
    if kind_of(node) == "Name":
        return [str(node).lower()]
    if kind_of(node) == "Data_Ref":
        # object(i)%field: the object and its subscripts are names of the scope;
        # the field is not.
        return list_names_in(node.items[0]) + [
            name
            for part in node.items[1:]
            if kind_of(part) != "Name"
            for name in list_names_in(getattr(part, "items", (None, None))[1])
        ]

    children = getattr(node, "items", None)
    if children is None:
        children = getattr(node, "content", ())
    return [name for child in children for name in list_names_in(child)]


def is_unit(node: Base) -> bool:
    """
    Tell whether a node is a module or a submodule: a unit whose routines are
    no internal routines, and which ``read_unit_name`` names.
    """
    return kind_of(node) in {"Module", "Submodule"}


def read_unit_name(node: Base) -> str:
    """
    Read the name of a module, ``flow``, or of a submodule, ``flow:step`` for
    ``submodule (flow:base) step``.
    """
    if kind_of(node) == "Module":
        return get_module_name(node)

    return get_submodule_names(node).write_unit_name()


def map_units(trees: Iterable[Base]) -> dict[str, Base]:
    """
    Map the modules and submodules of parsed sources by their names (see
    ``read_unit_name``).
    """
    return {
        read_unit_name(node): node
        for tree in trees
        for node in tree.content
        if is_unit(node)
    }


def read_chain_scope_name(
    chain: Sequence[Base], qualified: str, place: int
) -> str:
    """
    Read the name of the scope ``chain[place]`` of the routine ``qualified``
    whose scopes ``chain`` are.

    It is the name of a module or a submodule (see ``read_unit_name``), else
    the qualified name of the routine or of a host: ``config::step`` at place
    1 of ``config::step::inner``.
    """
    if is_unit(chain[place]):
        return read_unit_name(chain[place])

    # Each host routine drops one part of the qualified name.
    return qualified.rsplit("::", place)[0]


@dataclass
class Procedure:
    """A routine with the scopes its names can come from, innermost first."""

    # Its name after its module's and its hosts', in lower case, such as
    # ``flow::scale::inner`` (see ``collect_unit_names``).
    qualified: str
    node: Base
    hosts: tuple[Base, ...] = ()

    @property
    def chain(self) -> tuple[Base, ...]:
        """The routine's node, then those of its hosts: its scopes."""
        return (self.node, *self.hosts)

    def list_scopes_at(self, statement: Base) -> tuple[Base, ...]:
        """List the scopes at a statement, including enclosing BLOCKs."""
        blocks = (
            node
            for node in walk_ancestors(statement)
            if kind_of(node) == "Block_Construct"
        )
        return (*blocks, *self.chain)

    def is_internal(self) -> bool:
        """
        Tell whether the routine is written inside another routine or a main
        program, after its CONTAINS.
        """
        return bool(self.hosts) and not is_unit(self.hosts[0])

    def read_internal(self, node: Base) -> Procedure:
        """
        Read the internal routine ``node`` of this routine.

        It is ``flow::outer::scale`` for ``scale`` written in ``flow::outer``.
        """
        return Procedure(
            f"{self.qualified}::{read_routine_name(node)}", node, self.chain
        )


def read_header(node: Base) -> Base:
    """
    Read the statement that opens a routine or a main program.

    Raises ``ValueError`` for a node that has none.
    """
    header = (
        find_part(node, "Subroutine_Stmt")
        or find_part(node, "Function_Stmt")
        or find_part(node, "Program_Stmt")
    )
    if header is None:
        raise ValueError(
            f"A {kind_of(node)} has no SUBROUTINE, FUNCTION or PROGRAM statement"
        )
    return header


def read_routine_name(node: Base) -> str:
    """
    Read the lower-case name of a routine: ``step`` for ``subroutine step(a)``.
    """
    return get_routine_name(read_header(node))


def has_entry_statement(node: Base) -> bool:
    """Tell whether a routine has an ENTRY statement."""
    return any(kind_of(item) == "Entry_Stmt" for item in walk(node))


def list_dummy_names(node: Base) -> tuple[str, ...]:
    """
    List the lower-case names of the dummy arguments of a routine.

    For ``subroutine Scale(Arr, val, n)`` they are ``arr``, ``val`` and ``n``.
    A main program has none.
    """
    header = read_header(node)
    if kind_of(header) not in {"Subroutine_Stmt", "Function_Stmt"}:
        return ()
    return tuple(list_dummy_argument_names(header))


def collect_escaping_names(node: Base) -> set[str]:
    """
    Collect the lower-case names through which a routine's values leave it.

    They are its dummy arguments and, for a function, its result.
    """
    names = set(list_dummy_names(node))
    header = read_header(node)
    if kind_of(header) == "Function_Stmt":
        names.add(get_result_name(header))
    return names


def collect_unit_names(text: str) -> set[str]:
    """
    Collect the first parts of the names that select routines of ``text``.

    A module's routines are ``module::name``, an external routine is
    ``$external::name`` and a named main program ``$program::name``; internal
    routines add ``::name`` to their host's.
    """
    return {
        "$external",
        "$program",
        *(
            match.group(1).lower()
            for match in re.finditer(r"(?im)^\s*module\s+([a-z_]\w*)\b", text)
        ),
    }


# The characters that make a pattern a glob.
_GLOB = "*?["

# The name after SUBROUTINE, FUNCTION or PROGRAM, wherever a text writes one,
# also on a line that continues the keyword's, past comment and blank lines.
_DECLARED = re.compile(
    r"(?i)\b(?:subroutine|function|program)"
    r"(?:[ \t]|&[ \t]*(?:![^\n]*)?\n(?:[ \t]*(?:![^\n]*)?\n)*[ \t]*&?)+"
    r"([a-z_]\w*)"
)


# A word that goes on on the next line, which begins with ``&``: ``func&``
# then ``&tion``.
_SPLIT_WORD = re.compile(
    r"\w&[ \t]*(?:![^\n]*)?\n(?:[ \t]*(?:![^\n]*)?\n)*[ \t]*&\w"
)


class _Declared(NamedTuple):
    """The units of a text and the names it declares."""

    # The units, as ``collect_unit_names`` gives them.
    units: frozenset[str]

    # The names of its routines and programs, in lower case.
    names: frozenset[str]

    # Whether a word goes on on another line, which hides what it declares.
    split: bool


@lru_cache(maxsize=1024)
def _collect_declared(text: str) -> _Declared:
    """Collect the units of a text and the names it declares."""
    return _Declared(
        frozenset(collect_unit_names(text)),
        frozenset(name.lower() for name in _DECLARED.findall(text)),
        _SPLIT_WORD.search(text) is not None,
    )


def may_declare_routine(text: str, name: str) -> bool:
    """
    Tell whether a text may declare a routine of the lower-case ``name``,
    without parsing it.

    It may wherever SUBROUTINE, FUNCTION or PROGRAM stands before the name,
    whatever the **Header** names before them:
    ``pure real(8) function weighted(p)`` and
    ``real*8 pure function weighted(p)`` may declare ``weighted``.
    A text that goes on with a word on another line may declare any name.
    """
    declared = _collect_declared(text)
    return declared.split or name in declared.names


@dataclass(frozen=True)
class Selected:
    """
    The routines that patterns over qualified names stand for.

    A pattern is ``module::name`` or a glob over such names (see
    ``collect_unit_names`` for what stands in place of the module), in lower
    case.
    ``qualified in selected`` says whether a routine is one of them.
    """

    patterns: tuple[str, ...]

    @classmethod
    def make(cls, patterns: RoutinePatterns) -> Selected:
        """Make the selection of ``patterns``, which may be one already."""
        return (
            patterns
            if isinstance(patterns, Selected)
            else cls(tuple(pattern.lower() for pattern in patterns))
        )

    def __contains__(self, qualified: object) -> bool:
        return isinstance(qualified, str) and any(
            fnmatchcase(qualified, pattern) for pattern in self.patterns
        )

    def __bool__(self) -> bool:
        return bool(self.patterns)

    @cached_property
    def _parts(self) -> tuple[tuple[str, str | None], ...]:
        """
        Of each pattern, its first part and the plain name that follows it, if
        one does.
        """
        parts: list[tuple[str, str | None]] = []
        for pattern in self.patterns:
            unit, _, rest = pattern.partition("::")
            name = rest.split("::", 1)[0]
            parts.append(
                (
                    unit,
                    name
                    if name and not any(mark in name for mark in _GLOB)
                    else None,
                )
            )
        return tuple(parts)

    def may_hold(self, text: str) -> bool:
        """
        Check whether ``text`` may hold a selected routine, without parsing.

        A pattern's first part matches a unit of the text and, where a plain
        name follows it, the text may declare a routine or program of that
        name (see ``may_declare_routine``).
        That keeps a pattern for a routine of whichever module, ``*::name``,
        from holding in every text.
        """
        declared = _collect_declared(text)
        return any(
            (name is None or may_declare_routine(text, name))
            and any(fnmatchcase(item, unit) for item in declared.units)
            for unit, name in self._parts
        )

    def select_from(self, tree: Base) -> Iterator[Procedure]:
        """List the selected routines of a parsed source."""
        return (
            scope for scope in list_procedures(tree) if scope.qualified in self
        )

    def extend_with(self, patterns: Iterable[str]) -> Selected:
        """Make a selection of these routines and those of more patterns."""
        return Selected(
            (*self.patterns, *(pattern.lower() for pattern in patterns))
        )


# No modules or submodules by name: ``list_procedures`` then lists no routine
# of a submodule.
_NO_UNITS: Mapping[str, Base] = MappingProxyType({})

# Routines as a selection, or as the patterns that make one (see
# ``Selected.make``).
RoutinePatterns = Selected | Iterable[str]


def list_procedures(
    tree: Base, units: Mapping[str, Base] = _NO_UNITS
) -> Iterator[Procedure]:
    """
    List the routines of a parsed source, each with its hosts.

    A routine of a submodule has the submodule and its ancestors as hosts,
    which ``units`` maps by name (see ``map_units``). By default it maps
    none, so no submodule routine is listed: only the change summaries know
    them (#200). Bodies that inherit their headers also require ``units``,
    since rewrites need the header in the body itself.
    A separate module procedure is the routine of the scope that declares its
    interface, ``settings::set``; the submodule names its other routines,
    ``settings:impl::helper``.
    A submodule whose ancestors ``units`` leaves out lists no routines.
    """

    def list_subprograms(
        nodes: Iterable[Base], prefix: str, hosts: tuple[Base, ...]
    ) -> Iterator[Procedure]:
        for node in nodes:
            inherits_header = isinstance(node, Separate_Module_Subprogram)
            if inherits_header and units:
                statement = require_part(node, Module_Routine_Stmt.__name__)
            elif kind_of(node) in {
                "Subroutine_Subprogram",
                "Function_Subprogram",
            }:
                statement = read_header(node)
            else:
                continue

            name = get_routine_name(statement)
            owner = prefix
            if inherits_header or (
                hosts
                and kind_of(hosts[0]) == "Submodule"
                and is_separate_module_procedure(statement)
            ):
                interface = _find_separate_interface(name, hosts)
                if interface is None:
                    if inherits_header:
                        continue

                    # An explicit **Header** can stand alone.
                    owner = read_unit_name(hosts[-1])
                else:
                    owner = interface.owner
                    if inherits_header:
                        node = join_module_routine(statement, interface.header)

            scope = Procedure(f"{owner}::{name}", node, hosts)
            yield scope
            yield from list_internal(scope)

    def list_internal(scope: Procedure) -> Iterator[Procedure]:
        for node in list_written_in(scope.node):
            internal = scope.read_internal(node)
            yield internal
            yield from list_internal(internal)

    for module in (node for node in tree.content if kind_of(node) == "Module"):
        name = get_module_name(module)
        container = find_part(module, "Module_Subprogram_Part")
        yield from list_subprograms(
            container.content if container is not None else (), name, (module,)
        )

    for submodule in (
        node for node in tree.content if kind_of(node) == "Submodule"
    ):
        hosts = list_unit_chain(submodule, units)
        container = find_part(submodule, "Module_Subprogram_Part")
        if hosts is not None and container is not None:
            yield from list_subprograms(
                container.content, read_unit_name(submodule), hosts
            )

    # Program units of their own: external routines and the main program.
    yield from list_subprograms(tree.content, "$external", ())
    for program in (
        node for node in tree.content if kind_of(node) == "Main_Program"
    ):
        if (statement := find_part(program, "Program_Stmt")) is not None:
            scope = Procedure(
                "$program::" + str(statement.items[1]).lower(), program, ()
            )
            yield scope
            yield from list_internal(scope)


def list_unit_chain(
    unit: Base, units: Mapping[str, Base]
) -> tuple[Base, ...] | None:
    """
    List a module, or a submodule then its ancestors up to its module: the
    scopes of its names, which host its routines.

    ``units`` maps the ancestors by name (see ``map_units``); None where it
    leaves out one of them.
    """
    if kind_of(unit) == "Module":
        return (unit,)

    names = get_submodule_names(unit)
    hosts = [unit]
    while names.parent is not None:
        parent = units.get(names.write_parent_name())
        if parent is None or parent in hosts:
            return None
        hosts.append(parent)
        names = get_submodule_names(parent)

    module = units.get(names.ancestor)
    if module is None:
        return None
    return (*hosts, module)


class _ModuleInterface(NamedTuple):
    """The declaring scope and **Header** of a separate module routine."""

    owner: str
    header: Base


def _find_separate_interface(
    name: str, hosts: Sequence[Base]
) -> _ModuleInterface | None:
    """Find the nearest declaration of a separate module routine."""
    for host in hosts:
        for _, header in list_interface_bodies(host):
            if not is_separate_module_procedure(header):
                continue

            if get_routine_name(header) == name:
                return _ModuleInterface(read_unit_name(host), header)

    return None


def list_interface_bodies(
    scope: Base, *, abstract: bool = True
) -> Iterator[tuple[Base, Base]]:
    """
    List the interface bodies of the interface blocks of a scope, each with
    its **Header**: ``subroutine set()`` of ``interface`` ... ``end
    interface``.

    ``abstract`` tells whether those of abstract interface blocks count.
    """
    for block in list_children(find_part(scope, "Specification_Part")):
        if kind_of(block) != "Interface_Block" or (
            not abstract
            and normalize(require_part(block, "Interface_Stmt")).startswith(
                "abstract"
            )
        ):
            continue

        for body in list_children(block):
            header = find_part(body, "Subroutine_Stmt") or find_part(
                body, "Function_Stmt"
            )
            if header is not None:
                yield body, header


# The statements of a nest that holds nothing but loops, conditions and
# assignments.
NEST_STATEMENTS = frozenset(
    {
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "If_Stmt",
        "Assignment_Stmt",
    }
)

# The kind of a DO construct, and the statements that open and close one.
LOOP = "Block_Nonlabel_Do_Construct"
_LOOP_ENDS = frozenset({"Nonlabel_Do_Stmt", "End_Do_Stmt"})


class Counting(NamedTuple):
    """
    How a loop counts, as the source writes it: its variable in lower case, its
    bounds and its step, 1 if none.
    """

    variable: str
    lower: str
    upper: str
    step: str


@dataclass(frozen=True, eq=False)
class Loop:
    """
    A DO construct: its statements and, where it counts, its variable and
    bounds.
    """

    node: Base

    @classmethod
    def match(cls, node: object) -> Loop | None:
        """
        Make the loop that ``node`` is.

        Returns None for anything but a DO construct.
        """
        return (
            cls(node)
            if isinstance(node, Base) and kind_of(node) == LOOP
            else None
        )

    @cached_property
    def statement(self) -> Base:
        """The DO statement."""
        return require_part(self.node, "Nonlabel_Do_Stmt")

    @cached_property
    def end(self) -> Base:
        """The END DO statement."""
        return require_part(self.node, "End_Do_Stmt")

    @cached_property
    def counter(self) -> tuple[Base, list[Base]] | None:
        """
        The variable the loop counts with and its bounds; None for a loop
        without control and for a DO WHILE.
        """
        control = self.statement.items[1]
        return control.items[1] if control is not None else None

    @property
    def variable(self) -> str | None:
        """The lower-case name of the variable the loop counts with, or None."""
        return find_do_variable(self.statement)

    @property
    def limits(self) -> list[Base]:
        """
        The lower and upper bound and, where the source gives one, the step;
        empty if the loop does not count.
        """
        return list(self.counter[1]) if self.counter is not None else []

    @property
    def step(self) -> Base | None:
        """The explicit step of a counted loop, or None if omitted."""
        limits = self.limits
        return limits[2] if len(limits) == 3 else None

    def read_counting(self) -> Counting | None:
        """
        Read how the loop counts, as text.

        For ``do i = n, 1, -1`` it is ``("i", "n", "1", "- 1")``. Returns None
        for a loop that does not count.
        """
        if self.counter is None:
            return None

        limits = self.limits
        return Counting(
            str(self.counter[0]).lower(),
            *(str(limit) for limit in limits),
            *(["1"] if len(limits) == 2 else []),
        )

    def list_body(self, comments: bool = False) -> list[Base]:
        """
        List what stands between the DO and the END DO statement.

        With ``comments``, the comment lines are listed too.
        """
        return [
            item
            for item in self.node.content
            if kind_of(item) not in _LOOP_ENDS
            and (comments or kind_of(item) != "Comment")
        ]

    def find_inner(self) -> Loop | None:
        """Find the loop that is all the body holds; None for any other body."""
        body = self.list_body()
        return Loop.match(body[0]) if len(body) == 1 else None

    def runs_around_nests(self) -> bool:
        """
        Check whether the body holds a loop beside other statements.

        Such a loop runs around nests, or is one itself.
        """
        body = self.list_body()
        return len(body) > 1 and any(kind_of(item) == LOOP for item in body)

    def list_chain(self, depth: int | None = None) -> list[Loop]:
        """
        List the loops that stand directly inside one another, from this one
        down.

        With ``depth``, the list ends after that many loops.
        """
        chain: list[Loop] = [self]
        while (depth is None or len(chain) < depth) and (
            inner := chain[-1].find_inner()
        ) is not None:
            chain.append(inner)
        return chain


def find_do_variable(statement: Base) -> str | None:
    """
    Find the lower-case name of the variable a DO statement counts with.

    For ``do i = 1, n`` it is ``i``. Returns None for a DO without control and
    for a DO WHILE.
    """
    control = statement.items[1]
    return (
        str(control.items[1][0]).lower()
        if control is not None and control.items[1] is not None
        else None
    )


def _extract_dimension(attrs: str) -> tuple[str | None, str]:
    """
    Split the DIMENSION attribute off the text of attributes ``attrs``.

    Returns the text of its bounds, None where there is none, and the
    attributes without it: ``allocatable, dimension(n, 0:m)`` gives ``n, 0:m``
    and ``allocatable, ``. The bounds may hold parentheses of their own, as
    in ``dimension(size(a))``.
    """
    match = re.search(r"dimension\s*\(", attrs)
    closing = (
        find_closing_parenthesis(attrs, match.end() - 1)
        if match is not None
        else None
    )
    if match is None or closing is None:
        return None, attrs
    return attrs[match.end() : closing], attrs[: match.start()] + attrs[
        closing + 1 :
    ]


def read_entity_name(entity: Base) -> str:
    """
    Read the lower-case name that an entity of a type declaration declares.
    """
    return str(entity.items[0]).lower()


def find_entity_bounds(entity: Base) -> Base | None:
    """
    Find the array bounds that an entity of a type declaration has of its own.

    For ``w`` of ``real, dimension(2) :: v, w(3)`` they are ``3``. Returns None
    for an entity without bounds of its own, such as ``v``.
    """
    return entity.items[1]


def find_entity_initializer(entity: Base) -> Base | None:
    """
    Find the value that an entity of a type declaration starts with.

    For ``east`` of ``integer, parameter :: east = west + 1`` it is
    ``west + 1``. Returns None for an entity without one.
    """
    initialization = entity.items[3]
    return None if initialization is None else initialization.items[1]


class TypeDeclaration(NamedTuple):
    """
    A type declaration statement: its type, its attributes and its entities, as
    the source writes them.
    """

    statement: Base
    dtype: str
    attributes: list[str]
    entities: list[Base]

    @classmethod
    def read(cls, statement: Base) -> TypeDeclaration:
        dtype, attributes, entities = statement.items
        return cls(
            statement,
            str(dtype),
            [str(item) for item in list_children(attributes)],
            list(entities.items),
        )

    def split(self, names: Container[str]) -> tuple[list[Base], list[Base]]:
        """
        Split the entities by whether their names are among ``names``.

        Returns those whose names are not, then those whose names are, each in
        source order.
        """
        return (
            [
                entity
                for entity in self.entities
                if read_entity_name(entity) not in names
            ],
            [
                entity
                for entity in self.entities
                if read_entity_name(entity) in names
            ],
        )

    def write_statement(
        self,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """
        Write the statement that declares ``entities`` alone.

        Where ``attributes`` are given, they stand in place of its own. For
        ``real(8), allocatable :: Arr, w(3)`` and the entity ``w(3)``:

            REAL(KIND = 8), ALLOCATABLE :: w(3)
        """
        listed = [
            self.dtype,
            *(self.attributes if attributes is None else attributes),
        ]
        return f"{', '.join(listed)} :: {', '.join(map(str, entities))}"

    def write_line(
        self,
        indent: str,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """
        Write the statement of ``write_statement`` as a line of its own,
        indented by ``indent``.
        """
        return indent + self.write_statement(entities, attributes) + "\n"


def list_type_declarations(node: Base) -> Iterator[TypeDeclaration]:
    """
    List the type declaration statements that a routine or a module specifies.
    """
    return (
        TypeDeclaration.read(statement)
        for statement in list_children(find_part(node, "Specification_Part"))
        if kind_of(statement) == "Type_Declaration_Stmt"
    )


def _list_component_definitions(definition: Base) -> Iterator[TypeDeclaration]:
    """
    List the definitions of data components in a derived type.

    They are written as type declaration statements are.
    """
    # A comment or an empty line ends one part of the components and begins
    # another.
    return (
        TypeDeclaration.read(statement)
        for part in list_children(definition)
        if kind_of(part) == "Component_Part"
        for statement in list_children(part)
        if kind_of(statement) == "Data_Component_Def_Stmt"
    )


def read_declarations(node: Base) -> dict[str, Declaration]:
    """
    Read what declarations say of each entity, by its lower-case name.

    They are the type declarations of a routine or a module, or the component
    definitions of a derived type.
    """
    found: dict[str, Declaration] = {}
    for declaration in (
        *list_type_declarations(node),
        *_list_component_definitions(node),
    ):
        shared, stripped = _extract_dimension(
            ", ".join(declaration.attributes).lower()
        )
        for entity in declaration.entities:
            own = find_entity_bounds(entity)
            bounds = own if own is not None else shared
            found[read_entity_name(entity)] = Declaration(
                declaration.dtype,
                stripped,
                None if bounds is None else normalize(bounds),
                find_entity_initializer(entity) is not None,
            )
    return found


def find_declarations_end(node: Base) -> int:
    """
    Find the last line of a routine's header and specifications.

    What is declared anew goes after it.
    """
    ends = [
        span[1]
        for item in list_children(find_part(node, "Specification_Part"))
        if kind_of(item) != "Comment"
        and (span := find_line_span(item)) is not None
    ]
    return max([read_line_span(read_header(node))[1], *ends])


def read_header_margin(node: Base, lines: Sequence[str]) -> str:
    """
    Read what the declarations of a routine are indented by.

    It is taken from the last line of the routine's header (see
    ``make_margin``).
    """
    return make_margin(lines[read_line_span(read_header(node))[1] - 1])


# Keep the original imports working for callers outside the compiler.
read_heading = read_header
read_heading_margin = read_header_margin


def declare(
    node: Base,
    lines: Sequence[str],
    declarations: Iterable[str],
    margin: str | None = None,
    wrap: bool = False,
) -> Edit:
    """
    Make the edit that puts ``declarations`` after a routine's specifications.

    Each goes on a line of its own, indented by ``margin`` or, without one,
    as the routine's declarations are. With ``wrap``, one that is long goes on
    in the lines after it.
    """
    margin = read_header_margin(node, lines) if margin is None else margin
    written = (
        [line for item in declarations for line in wrap_statement(item, margin)]
        if wrap
        else [margin + item + "\n" for item in declarations]
    )
    return Edit.insert_after(find_declarations_end(node), written)


@dataclass
class Rewrite:
    """
    A pass over one source: the routines it rewrites, and the edits it makes
    against the lines it parsed.
    """

    text: str
    selected: Selected
    lines: list[str] = field(init=False)
    edits: list[Edit] = field(default_factory=lambda: [])

    def __post_init__(self) -> None:
        self.lines = self.text.splitlines(keepends=True)

    @classmethod
    def begin(
        cls,
        text: str,
        procedures: RoutinePatterns,
        marker: re.Pattern[str] | None = None,
    ) -> Rewrite | None:
        """
        Begin the pass over ``text``.

        Returns None where the text can hold no selected routine, or has no
        ``marker`` where one is given.
        """
        selected = Selected.make(procedures)
        if (
            marker is not None and marker.search(text) is None
        ) or not selected.may_hold(text):
            return None
        return cls(text, selected)

    @cached_property
    def tree(self) -> Base:
        return parse_fortran(self.text)

    def list_procedures(self) -> Iterator[tuple[Procedure, Base]]:
        """
        List the selected routines that have statements, each with its execution
        part.
        """
        for scope in self.selected.select_from(self.tree):
            if (
                execution := find_part(scope.node, "Execution_Part")
            ) is not None:
                yield scope, execution

    def declare(
        self,
        node: Base,
        declarations: Sequence[str],
        margin: str | None = None,
        wrap: bool = False,
    ) -> None:
        """
        Declare ``declarations``, if there are any, after the specifications of
        a routine (see ``declare``).
        """
        if declarations:
            self.edits.append(
                declare(node, self.lines, declarations, margin, wrap)
            )

    def write_result(self, ties_by_text: bool = False) -> str:
        """
        Write the text with the edits applied (see ``apply_edits`` for
        ``ties_by_text``).
        """
        return "".join(
            apply_edits(self.lines, self.edits, ties_by_text=ties_by_text)
        )


# The nodes that may call a routine: a CALL statement, and the references with
# arguments that may be function references.
_CALLING = frozenset(
    {"Call_Stmt", "Part_Ref", "Function_Reference", "Structure_Constructor"}
)


def read_called_name(node: Base) -> str | None:
    """
    Read the name that a node may call a routine by, as written.

    ``Step`` for ``call Step(x)`` and for ``Step(x)``; None for
    ``call o%step(x)`` and for a node that calls nothing.
    A reference with arguments may name an array too: the caller must check.
    """
    if kind_of(node) not in _CALLING:
        return None

    designator = get_designator(node)
    if kind_of(designator) not in {"Name", "Type_Name"}:
        return None
    return str(designator)


def map_actual_arguments(
    call: Base, dummies: Sequence[str]
) -> dict[str, Base] | None:
    """
    Map each dummy argument to the actual argument a call gives it, if any.

    ``dummies`` are those of the routine called, in order.
    ``{"a": x, "c": z}`` for ``call s(x, c=z)`` and the dummies ``a``, ``b``
    and ``c``.
    None for an association that is not plain: an argument without a keyword
    after one with a keyword, more arguments than dummies, or a keyword that is
    no dummy.
    """
    actuals: dict[str, Base] = {}
    keywords = False
    for position, argument in enumerate(list_actual_arguments(call)):
        keyword = get_keyword_argument(argument)
        if keyword is not None:
            keywords = True
            actuals[keyword.name] = keyword.value
        elif keywords or position >= len(dummies):
            return None
        else:
            actuals[dummies[position]] = argument
    return actuals if set(actuals) <= set(dummies) else None


def find_local_candidate[Known](
    scope: Procedure, name: str, procedures: Mapping[str, Known]
) -> Known | None:
    """
    Find the innermost routine of this name that a pass could handle.

    The table holds routines by qualified name. A match is a candidate for
    a rewrite or a refusal record. Before rewriting, check that the call
    means it with ``calls.find_reason_in_caller``.
    """
    qualified = scope.qualified
    while qualified:
        found = procedures.get(qualified + "::" + name)
        if found is not None:
            return found

        qualified = qualified.rpartition("::")[0]
    return None
