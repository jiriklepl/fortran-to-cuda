"""
The procedures of a source, and what the passes read of their trees and write
into their text.

Each function takes a parsed tree (see ``compiler.frontend.syntax``) or the
lines of the text it was parsed from; none changes a tree.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from typing import Any, NamedTuple, TypedDict

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_actual_arguments,
    list_children,
    parse_fortran,
    read_designator,
    read_keyword_argument,
    read_module_name,
    require_part,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    find_closing_parenthesis,
    find_top_level_parts,
    make_margin,
    rename_in_lines,
    wrap_statement,
)


class Place(TypedDict):
    """
    What the record of a pass is about: a statement or a construct of a
    procedure, by its first line.
    """

    procedure: str
    line: int


class Kept(Place):
    """What a pass leaves as it is, and why."""

    reason: str


# The most elements of an array that a pass writes element by element: a small
# matrix, or a few sums at once.
SMALL_ARRAY_ELEMENTS = 16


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


@dataclass
class Procedure:
    """A procedure with the scopes its names can come from, innermost first."""

    # Its name after its module's and its hosts', in lower case, such as
    # ``flow::scale::inner`` (see ``collect_unit_names``).
    qualified: str
    node: Base
    hosts: tuple[Base, ...] = ()

    def is_internal(self) -> bool:
        """
        Tell whether the routine is written inside another routine or a main
        program, after its CONTAINS.
        """
        return bool(self.hosts) and kind_of(self.hosts[0]) != "Module"

    def read_internal(self, node: Base) -> Procedure:
        """
        Read the internal routine ``node`` of this routine.

        It is ``flow::outer::scale`` for ``scale`` written in ``flow::outer``.
        """
        return Procedure(
            f"{self.qualified}::{read_routine_name(node)}",
            node,
            (self.node, *self.hosts),
        )


def read_heading(node: Base) -> Base:
    """
    Read the statement that opens a procedure or a main program.

    Raises ``ValueError`` for a node that has none.
    """
    heading = (
        find_part(node, "Subroutine_Stmt")
        or find_part(node, "Function_Stmt")
        or find_part(node, "Program_Stmt")
    )
    if heading is None:
        raise ValueError(
            f"A {kind_of(node)} has no SUBROUTINE, FUNCTION or PROGRAM statement"
        )
    return heading


def read_routine_name(node: Base) -> str:
    """
    Read the lower-case name of a routine: ``step`` for ``subroutine step(a)``.
    """
    return str(read_heading(node).items[1]).lower()


def list_dummy_names(node: Base) -> tuple[str, ...]:
    """
    List the lower-case names of the dummy arguments of a procedure.

    For ``subroutine Scale(Arr, val, n)`` they are ``arr``, ``val`` and ``n``.
    A main program has none.
    """
    heading = read_heading(node)
    if (
        kind_of(heading) not in {"Subroutine_Stmt", "Function_Stmt"}
        or heading.items[2] is None
    ):
        return ()
    return tuple(
        str(item).lower() for item in getattr(heading.items[2], "items", ())
    )


def collect_escaping_names(node: Base) -> set[str]:
    """
    Collect the lower-case names through which a procedure's values leave it.

    They are its dummy arguments and, for a function, its result.
    """
    names = set(list_dummy_names(node))
    heading = read_heading(node)
    if kind_of(heading) == "Function_Stmt":
        result = str(heading.items[1]).lower()
        for item in getattr(heading.items[3], "items", None) or ():
            if item is not None and kind_of(item) == "Name":
                result = str(item).lower()
        names.add(result)
    return names


def collect_unit_names(text: str) -> set[str]:
    """
    Collect the first parts of the names that select procedures of ``text``.

    A module's procedures are ``module::name``, an external procedure is
    ``$external::name`` and a named main program ``$program::name``; internal
    procedures add ``::name`` to their host's.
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

# The name after SUBROUTINE, FUNCTION or PROGRAM, wherever a text writes one.
_DECLARED = re.compile(
    r"(?i)\b(?:subroutine|function|program)[ \t]+([a-z_]\w*)"
)


@lru_cache(maxsize=1024)
def _collect_declared(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """
    Collect the units of a text and the names it declares.

    The units are those of ``collect_unit_names``; the names are those of its
    procedures and programs, in lower case.
    """
    return frozenset(collect_unit_names(text)), frozenset(
        name.lower() for name in _DECLARED.findall(text)
    )


@dataclass(frozen=True)
class Selected:
    """
    The procedures that patterns over qualified names stand for.

    A pattern is ``module::name`` or a glob over such names (see
    ``collect_unit_names`` for what stands in place of the module), in lower
    case.
    ``qualified in selected`` says whether a procedure is one of them.
    """

    patterns: tuple[str, ...]

    @classmethod
    def make(cls, patterns: Selected | Iterable[str]) -> Selected:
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
        Check whether ``text`` may hold a selected procedure, without parsing.

        A pattern's first part matches a unit of the text and, where a plain
        name follows it, the text declares a procedure or program of that
        name. That keeps a pattern for a procedure of whichever module,
        ``*::name``, from holding in every text.
        """
        units, declared = _collect_declared(text)
        return any(
            (name is None or name in declared)
            and any(fnmatchcase(item, unit) for item in units)
            for unit, name in self._parts
        )

    def select_from(self, tree: Base) -> Iterator[Procedure]:
        """List the selected procedures of a parsed source."""
        return (
            scope for scope in list_procedures(tree) if scope.qualified in self
        )

    def extend_with(self, patterns: Iterable[str]) -> Selected:
        """Make a selection of these procedures and those of more patterns."""
        return Selected(
            (*self.patterns, *(pattern.lower() for pattern in patterns))
        )


def list_written_in(node: Base) -> Iterator[Base]:
    """
    List the functions and subroutines written in a module or a routine,
    after its CONTAINS.
    """
    for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part"):
        found = find_part(node, part)
        for item in found.content if found is not None else ():
            if kind_of(item) in {
                "Function_Subprogram",
                "Subroutine_Subprogram",
            }:
                yield item


def list_procedures(tree: Base) -> Iterator[Procedure]:
    def list_subprograms(
        nodes: Iterable[Base], prefix: str, hosts: tuple[Base, ...]
    ) -> Iterator[Procedure]:
        for node in nodes:
            statement = (
                read_heading(node)
                if kind_of(node)
                in {"Subroutine_Subprogram", "Function_Subprogram"}
                else None
            )
            if statement is None:
                continue

            scope = Procedure(
                prefix + "::" + str(statement.items[1]).lower(), node, hosts
            )
            yield scope
            yield from list_internal(scope)

    def list_internal(scope: Procedure) -> Iterator[Procedure]:
        for node in list_written_in(scope.node):
            internal = scope.read_internal(node)
            yield internal
            yield from list_internal(internal)

    for module in (node for node in tree.content if kind_of(node) == "Module"):
        name = read_module_name(module)
        container = find_part(module, "Module_Subprogram_Part")
        yield from list_subprograms(
            container.content if container is not None else (), name, (module,)
        )

    # Program units of their own: external procedures and the main program.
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
        chain = [self]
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


def collect_integer_variables(texts: Iterable[str]) -> dict[str, str]:
    """
    Collect the integer scalar variables of the modules in ``texts``.

    Each lower-case name comes with its type spec in lower case and without
    spaces, such as ``integer(kind=8)``. A name that modules declare with
    different types is left out: without scoping, which one a use means is
    not known.
    """
    types: dict[str, str] = {}
    conflicting: set[str] = set()
    for text in texts:
        if not re.search(r"(?im)^\s*module\s+(?!procedure\b)\w", text):
            continue

        for module in (
            node
            for node in parse_fortran(text).content
            if kind_of(node) == "Module"
        ):
            for name, declared in read_declarations(module).items():
                dtype = normalize(declared.dtype)
                if (
                    declared.bounds is None
                    and "parameter" not in declared.attributes
                    and types.setdefault(name, dtype) != dtype
                ):
                    conflicting.add(name)
    return {
        name: dtype
        for name, dtype in types.items()
        if dtype.startswith("integer") and name not in conflicting
    }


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
    List the type declaration statements that a procedure or a module specifies.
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

    They are the type declarations of a procedure or a module, or the
    component definitions of a derived type.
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


def read_visible_declarations(scope: Procedure) -> dict[str, Declaration]:
    """
    Read what type declarations say of the names a procedure sees.

    A name is the procedure's own where it declares one, else that of the
    innermost host that does.
    """
    declared: dict[str, Declaration] = {}
    for host in (*reversed(scope.hosts), scope.node):
        declared.update(read_declarations(host))
    return declared


def find_declarations_end(node: Base) -> int:
    """
    Find the last line of a procedure's heading and specifications.

    What is declared anew goes after it.
    """
    ends = [
        span[1]
        for item in list_children(find_part(node, "Specification_Part"))
        if kind_of(item) != "Comment"
        and (span := find_line_span(item)) is not None
    ]
    return max([read_line_span(read_heading(node))[1], *ends])


def read_heading_margin(node: Base, lines: Sequence[str]) -> str:
    """
    Read what the declarations of a procedure are indented by.

    It is taken from the last line of the procedure's heading (see
    ``make_margin``).
    """
    return make_margin(lines[read_line_span(read_heading(node))[1] - 1])


def declare(
    node: Base,
    lines: Sequence[str],
    declarations: Iterable[str],
    margin: str | None = None,
    wrap: bool = False,
) -> Edit:
    """
    Make the edit that puts ``declarations`` after a procedure's specifications.

    Each goes on a line of its own, indented by ``margin`` or, without one,
    as the procedure's declarations are. With ``wrap``, one that is long goes
    on in the lines after it.
    """
    margin = read_heading_margin(node, lines) if margin is None else margin
    written = (
        [line for item in declarations for line in wrap_statement(item, margin)]
        if wrap
        else [margin + item + "\n" for item in declarations]
    )
    return Edit.insert_after(find_declarations_end(node), written)


@dataclass
class Rewrite:
    """
    A pass over one source: the procedures it rewrites, and the edits it makes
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
        procedures: Selected | Iterable[str],
        marker: re.Pattern[str] | None = None,
    ) -> Rewrite | None:
        """
        Begin the pass over ``text``.

        Returns None where the text can hold no selected procedure, or has no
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
        List the selected procedures that have statements, each with its
        execution part.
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
        a procedure (see ``declare``).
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


def rename_in_copy(copy: Sequence[str], routine: Base, name: str) -> list[str]:
    """
    Write the lines of a copy of a routine with the copy's name ``name``
    where the routine names itself.

    ``copy`` holds the copy's header, which names the copy already, then its
    other lines.
    An END statement that names the routine names the copy, and the result of
    a function that goes by the function's name goes by the copy's, where a
    line names it outside its comment and its character constants:

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f
          f = 2 * x
        end function f

    becomes, for the function ``f``,

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f_fort_1
          f_fort_1 = 2 * x
        end function f_fort_1
    """
    original = read_routine_name(routine)
    ending = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        copy[-1],
    )
    renamed = [*copy[:-1], ending]
    if kind_of(read_heading(routine)) != "Function_Stmt" or re.search(
        r"(?i)\bresult\s*\(", copy[0]
    ):
        return renamed

    return [renamed[0], *rename_in_lines(renamed[1:], {original: name})]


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
    A reference with arguments may name an array too: ``find_called`` tells.
    """
    if kind_of(node) not in _CALLING:
        return None

    designator = read_designator(node)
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
        keyword = read_keyword_argument(argument)
        if keyword is not None:
            keywords = True
            actuals[keyword.name] = keyword.value
        elif keywords or position >= len(dummies):
            return None
        else:
            actuals[dummies[position]] = argument
    return actuals if set(actuals) <= set(dummies) else None


def find_called[Known](
    scope: Procedure, name: str, procedures: Mapping[str, Known]
) -> Known | None:
    """
    Find what ``procedures`` holds for the procedure that ``scope`` calls by
    ``name``.

    ``procedures`` is keyed by qualified name; None is returned where it
    holds nothing for the procedure. A name is that of the innermost
    procedure that declares it: an internal procedure of the caller, one of a
    host of the caller, or a procedure of the module.
    """
    qualified = scope.qualified
    while qualified:
        found = procedures.get(qualified + "::" + name)
        if found is not None:
            return found

        qualified = qualified.rpartition("::")[0]
    return None
