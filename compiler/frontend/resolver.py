"""
What a name means in a scope of the sources: which scope gives it its meaning,
and the name it has there.

The frontend, the passes on the source text and the reader of **Named
constants** all ask this one resolver (see ``Resolver``).
A name means what the innermost scope that names it says.
A scope names what it gives a meaning of its own (see ``ScopeNames``), what
its USE statements bring, and, where it has an INCLUDE line, any name.
In::

    module grid
      real :: dx(10)
    contains
      subroutine step()
        use sizes, only: dx
        dx = 1
      end subroutine
    end module

``dx`` in ``step`` is the variable ``dx`` of ``sizes``, not the array of
``grid``.
The resolver assumes one source per module: a preparation refuses a project
whose sources hold one module twice.
"""

from __future__ import annotations

import re
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from fnmatch import fnmatchcase
from typing import NamedTuple, Protocol

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    get_access_spec,
    get_array_specs,
    get_entry_names,
    get_generic_name,
    get_module_name,
    get_result_name,
    get_routine_name,
    is_separate_module_procedure,
    kind_of,
    list_access_names,
    list_attributes,
    list_children,
    list_constant_names,
    list_data_objects,
    list_declared_names,
    list_dummy_argument_names,
    list_entity_names,
    list_enumerators,
    list_equivalence_objects,
    list_namelist_groups,
    list_written_in,
    parse_fortran,
    require_part,
)
from compiler.frontend.uses import (
    is_intrinsic_module,
    may_bring_intrinsic_name,
    may_mean_source,
    read_use_statement,
)

# The line that opens a module, with the module's name.
_MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")

# The most nodes whose readings a ``NodeCache`` keeps.
# A routine and its hosts are asked about many times in a row.
_KEPT_NODES = 64

# The statements that give each name of their list an attribute, and nothing
# else: ``save :: k`` names ``k``.
_LISTING = frozenset(
    {
        "Bind_Stmt",
        "Intent_Stmt",
        "Optional_Stmt",
        "Protected_Stmt",
        "Save_Stmt",
        "Value_Stmt",
    }
)

# The statements that may give an entity of an outer scope an attribute in
# this one (Fortran 2018, 8.5.4 and 8.5.20): a name that only they mention
# means what the sources do not show.
_UNDECIDING = frozenset({"Asynchronous_Stmt", "Volatile_Stmt"})

# The statements that give names an array spec or storage, which
# ``syntax.get_array_specs`` reads.
SHAPING = frozenset(
    {
        "Allocatable_Stmt",
        "Common_Stmt",
        "Dimension_Stmt",
        "Pointer_Stmt",
        "Target_Stmt",
    }
)

# The statements whose names are no variables.
_NO_VARIABLES = frozenset(
    {
        "Enum_Def",
        "External_Stmt",
        "Interface_Block",
        "Intrinsic_Stmt",
        "Procedure_Declaration_Stmt",
    }
)

# The statements that give names more than a type and a shape.
_ATTRIBUTING = frozenset(
    {
        "Data_Stmt",
        "Equivalence_Stmt",
        "Parameter_Stmt",
        *_LISTING,
        *(SHAPING - {"Dimension_Stmt"}),
    }
)


def _list_held_modules(text: str) -> list[str]:
    """
    List the lower-case names of the modules that a source opens, in order.

    ``["kinds", "flow"]`` for a source that holds ``module kinds`` and then
    ``module flow``.
    """
    return [name.lower() for name in _MODULE_LINE.findall(text)]


def map_held_modules[Source](
    texts: Mapping[Source, str],
) -> dict[str, list[Source]]:
    """
    Map each module that ``texts`` hold to the sources that hold it, in order:
    more than one where sources hold the module twice.
    """
    holding: dict[str, list[Source]] = {}
    for source, text in texts.items():
        for module in _list_held_modules(text):
            holding.setdefault(module, []).append(source)
    return holding


class Import(NamedTuple):
    """
    A USE statement: its module, whether it has ONLY, the names it brings, each
    with its name there, and the module's nature.

    For ``use fields, only: u => velocity, p``: ``fields``, True,
    ``{"u": "velocity", "p": "p"}`` and ``""``.
    """

    module: str
    only: bool
    names: dict[str, str]

    # ``intrinsic`` or ``non_intrinsic`` where the statement says which module
    # it means, else empty (see ``uses.is_intrinsic_module``).
    nature: str


def read_imports(node: Base) -> list[Import]:
    """Read the USE statements of a scope."""
    found: list[Import] = []
    for statement in list_children(find_part(node, "Specification_Part")):
        if kind_of(statement) != "Use_Stmt":
            continue

        use = read_use_statement(statement)

        # Operators and assignments are no names of variables.
        names = {
            item.local: item.remote
            for item in use.items
            if re.fullmatch(r"\w+", item.local)
            and re.fullmatch(r"\w+", item.remote)
        }
        found.append(Import(use.module, use.only, names, use.nature))
    return found


def list_whole_uses(imports: Iterable[Import]) -> list[str]:
    """
    List the modules that USE statements use without ONLY: ``["grid"]`` for
    ``use grid`` and ``use flow, only: scale``.
    """
    return [statement.module for statement in imports if not statement.only]


def list_listed_names(imports: Iterable[Import]) -> list[str]:
    """
    List the names that USE statements list, by the names that they give:
    ``["s"]`` for ``use flow, only: s => scale``.
    """
    return [local for statement in imports for local in statement.names]


class Brought(NamedTuple):
    """
    A module that a USE statement may bring a name from, and the name that the
    module gives it.
    """

    module: str
    original_name: str

    # Whether the statement lists the name: in its ONLY list, or renamed.
    listed: bool

    # The nature that the statement gives the module (see ``Import``).
    nature: str


def list_brought_from(
    imports: Iterable[Import], name: str
) -> Iterator[Brought]:
    """
    List the modules that USE statements may bring a name from.

    After ``use grid`` and ``use fields, only: u => velocity``, the name ``u``
    may come from ``Brought("grid", "u", listed=False, nature="")`` and
    ``Brought("fields", "velocity", listed=True, nature="")``.
    A statement without ONLY brings no name of its module that a statement of
    the same module renames (Fortran 2018, 14.2.2): after
    ``use grid, only: h => dx`` and ``use grid``, ``dx`` comes from no module.
    """
    imports = list(imports)
    renamed = {
        (statement.module, there)
        for statement in imports
        for local, there in statement.names.items()
        if local != there
    }
    for statement in imports:
        module, nature = statement.module, statement.nature
        if name in statement.names:
            yield Brought(
                module, statement.names[name], listed=True, nature=nature
            )
        elif not statement.only and (module, name) not in renamed:
            yield Brought(module, name, listed=False, nature=nature)


class Access(NamedTuple):
    """
    What a module lets the scopes that use it see: whether a name is public
    where nothing names it, and, by name, whether one is.
    """

    public: bool
    named: dict[str, bool]

    def shows(self, name: str) -> bool:
        """Tell whether the module lets the scopes that use it see ``name``."""
        return self.named.get(name, self.public)


def read_access(node: Base) -> Access:
    """
    Read which names a module lets the scopes that use it see.

    A PUBLIC or PRIVATE statement without names sets the default.
    One with names, and a PUBLIC or PRIVATE attribute, set it for those names.
    In a module that declares::

        private
        public :: step
        real, public :: dt
        real :: dx

    the scopes that use it see ``step`` and ``dt``, but not ``dx``.
    """
    public = True
    named: dict[str, bool] = {}
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Access_Stmt":
            is_public = get_access_spec(statement) == "public"
            listed = list_access_names(statement)
            if listed is None:
                public = is_public
            else:
                named |= dict.fromkeys(listed, is_public)
            continue

        if kind in {"Type_Declaration_Stmt", "Procedure_Declaration_Stmt"}:
            declaring_statement = statement
        elif kind == "Derived_Type_Def":
            declaring_statement = require_part(statement, "Derived_Type_Stmt")
        else:
            continue

        attributes = list_attributes(declaring_statement)
        declared = list_declared_names(declaring_statement)
        for attribute in attributes:
            if attribute.upper() in {"PUBLIC", "PRIVATE"}:
                named |= dict.fromkeys(declared, attribute.upper() == "PUBLIC")
    return Access(public=public, named=named)


def _read_include_line(node: Base) -> str | None:
    """
    Read the first INCLUDE line of a scope's own, as written:
    ``INCLUDE 'shared.inc'``.

    Returns None where it has none.
    In its specification part, the file may declare any name, give any
    attribute and, in a module, make any name public or private.
    After its CONTAINS, the file may write a routine of any name.
    """
    written = (
        item
        for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part")
        for item in list_children(find_part(node, part))
    )
    return next(
        (
            str(item)
            for item in (*walk(find_part(node, "Specification_Part")), *written)
            if kind_of(item) == "Include_Stmt"
        ),
        None,
    )


def _read_first_name(node: Base) -> str:
    """
    Read the lower-case name that an object of a DATA or EQUIVALENCE statement
    begins with: ``b`` for ``b(i)`` and for ``b%c``.
    """
    return next(
        str(item).lower() for item in walk(node) if kind_of(item) == "Name"
    )


def _list_named_by(statement: Base) -> Iterator[str]:
    """
    List the lower-case names that a statement of a specification part names:
    those it declares, or gives an attribute, a value or storage.

    It leaves out the names that it only reads, such as ``n`` in
    ``dimension a(n)`` or in ``parameter (m = n + 1)``.
    """
    kind = kind_of(statement)
    if kind in {
        "Type_Declaration_Stmt",
        "Procedure_Declaration_Stmt",
        "External_Stmt",
        "Intrinsic_Stmt",
    }:
        yield from list_declared_names(statement)
    elif kind == "Derived_Type_Def":
        yield from list_declared_names(
            require_part(statement, "Derived_Type_Stmt")
        )
    elif kind == "Interface_Block":
        yield from _list_interface_names(statement)
    elif kind == "Parameter_Stmt":
        yield from list_constant_names(statement)
    elif kind in _LISTING | _UNDECIDING:
        yield from list_entity_names(statement)
    elif kind == "Data_Stmt":
        yield from map(_read_first_name, list_data_objects(statement))
    elif kind == "Enum_Def":
        yield from list_enumerators(statement)
    elif kind in SHAPING:
        yield from get_array_specs(statement)
    elif kind == "Equivalence_Stmt":
        yield from map(_read_first_name, list_equivalence_objects(statement))


def _find_header(node: Base) -> Base | None:
    """
    Find the **Header** of a routine or of an interface body; None for any
    other node.
    """
    return find_part(node, "Subroutine_Stmt") or find_part(
        node, "Function_Stmt"
    )


def _list_interface_names(block: Base) -> Iterator[str]:
    """
    List the lower-case names that an interface block gives: its generic
    name and the names of its interface bodies.
    """
    generic = get_generic_name(block)
    if generic is not None:
        yield generic

    for body in block.content:
        header = _find_header(body)
        if header is not None:
            yield get_routine_name(header)


def _list_entries(routine: Base) -> Iterator[Base]:
    """List the ENTRY statements of a routine."""
    # An ENTRY statement among the declarations stands in a part of its own.
    statements = [
        *(
            statement
            for part in list_children(find_part(routine, "Specification_Part"))
            if kind_of(part) == "Implicit_Part"
            for statement in list_children(part)
        ),
        *list_children(find_part(routine, "Execution_Part")),
    ]
    return (
        statement
        for statement in statements
        if kind_of(statement) == "Entry_Stmt"
    )


def _list_header_names(node: Base) -> Iterator[str]:
    """
    List the lower-case names that a routine's **Header** gives: its **Dummy
    arguments** and, for a function, its result.
    """
    header = _find_header(node)
    if header is None:
        return

    yield from list_dummy_argument_names(header)
    if kind_of(header) == "Function_Stmt":
        yield get_result_name(header)


def _list_specification_statements(node: Base) -> Iterator[Base]:
    """List the statements of a scope's specification part."""
    for statement in list_children(find_part(node, "Specification_Part")):
        # The parser holds PARAMETER, DATA and ENTRY statements among the
        # IMPLICIT ones where they come first.
        if kind_of(statement) == "Implicit_Part":
            yield from list_children(statement)
        else:
            yield statement


class ScopeNames(NamedTuple):
    """
    What a module, a routine, a main program or a BLOCK construct names
    itself: the names it gives a meaning of its own, which hides what an outer
    scope means by them.

    Also the USE statements that may bring it other names, and its INCLUDE
    line, whose file may bring any name.
    """

    # What its specification part declares, gives an attribute, a value or
    # storage (type declarations, attribute statements, PARAMETER, SAVE, DATA,
    # NAMELIST groups and objects, enumerators, interfaces, PROCEDURE,
    # EXTERNAL and INTRINSIC statements, derived types), the names of its
    # **Header**, the routines it writes, and their ENTRY names.
    # A PUBLIC or PRIVATE statement names nothing: its names may be brought.
    named: frozenset[str]

    # Those of ``named`` that it gives a meaning that is no variable: the
    # routines it writes or names, their ENTRY names, namelist groups and
    # enumerators.
    not_variables: frozenset[str]

    # Those of ``not_variables`` that its generic interfaces give.
    generics: frozenset[str]

    # The derived types that it defines.
    types: frozenset[str]

    # Those of ``named`` that a statement other than a type declaration or a
    # DIMENSION statement gives an attribute, a value or storage, such as
    # ``k`` after ``save :: k`` or ``data k /1/``.
    attributed: frozenset[str]

    # The names that only VOLATILE and ASYNCHRONOUS statements mention: they
    # may be those of an outer scope or the scope's own, so what they mean the
    # sources do not show.
    undecided: frozenset[str]

    # The objects of its NAMELIST groups that it names in no other way.
    # Each means what a reference to it means: what a USE statement brings,
    # else what an outer scope means by it, and where none names it, an
    # implicit variable of this scope.
    listed: frozenset[str]

    # The objects of each namelist group that it declares, by the group's name:
    # ``{"settings": {"k", "x"}}`` for ``namelist /settings/ k, x``.
    # A group that several NAMELIST statements name has the objects of each.
    namelists: Mapping[str, frozenset[str]]

    imports: list[Import]

    # The first INCLUDE line of its own (see ``_read_include_line``).
    # None where it has none.
    include: str | None

    @property
    def includes(self) -> bool:
        """Tell whether the scope includes a file."""
        return self.include is not None

    def mentions(self, name: str) -> bool:
        """
        Tell whether the scope mentions ``name`` itself: names it, leaves its
        meaning undecided, or lists it in a namelist group.
        """
        return (
            name in self.named or name in self.undecided or name in self.listed
        )


def _read_scope_names(node: Base) -> ScopeNames:
    """
    Read what a module, a routine, a main program or a BLOCK construct names.

    For::

        subroutine step(a)
          real :: a(10)
          integer :: k
          save :: k
          namelist /settings/ k
        contains
          subroutine inner()
          end subroutine
        end subroutine

    it names ``a``, ``k``, ``settings`` and ``inner``, of which ``settings``
    and ``inner`` are no variables, and the SAVE statement gives ``k`` an
    attribute.
    """
    named = set(_list_header_names(node))
    not_variables: set[str] = set()
    generics: set[str] = set()
    attributed: set[str] = set()
    undecided: set[str] = set()
    listed: set[str] = set()
    namelists: dict[str, frozenset[str]] = {}
    for statement in _list_specification_statements(node):
        kind = kind_of(statement)
        if kind == "Namelist_Stmt":
            for group in list_namelist_groups(statement):
                objects = frozenset(map(_read_first_name, group.objects))
                not_variables.add(group.name)
                listed |= objects
                namelists[group.name] = (
                    namelists.get(group.name, frozenset()) | objects
                )
            continue

        names = set(_list_named_by(statement))
        if kind in _UNDECIDING:
            undecided |= names
            continue

        named |= names
        if kind in _NO_VARIABLES:
            not_variables |= names
        elif kind in _ATTRIBUTING:
            attributed |= names

        generic = (
            get_generic_name(statement) if kind == "Interface_Block" else None
        )
        if generic is not None:
            generics.add(generic)

    for routine in list_written_in(node):
        # The body of a separate module procedure names nothing: its name is
        # that of the interface body that a module or submodule declares.
        header = _find_header(routine)
        if header is not None and not is_separate_module_procedure(header):
            not_variables.add(get_routine_name(header))
        for entry in _list_entries(routine):
            not_variables.add(get_entry_names(entry).name)

    for entry in map(get_entry_names, _list_entries(node)):
        named.update((entry.name, *entry.dummy_arguments))
        named.update([entry.result] if entry.result is not None else [])

    named |= not_variables
    return ScopeNames(
        named=frozenset(named),
        not_variables=frozenset(not_variables),
        generics=frozenset(generics),
        types=frozenset(
            name
            for statement in _list_specification_statements(node)
            if kind_of(statement) == "Derived_Type_Def"
            for name in _list_named_by(statement)
        ),
        attributed=frozenset(attributed & named),
        undecided=frozenset(undecided - named),
        listed=frozenset(listed - named - undecided),
        namelists=namelists,
        imports=read_imports(node),
        include=_read_include_line(node),
    )


class Declared(NamedTuple):
    """
    The scope that names a name, and the name it has there.

    After ``use sizes, only: p => nx``, ``p`` means
    ``Declared("sizes", "nx")``.
    """

    # The module that names the name.
    # None for a scope that the lookup was asked about.
    module: str | None

    name: str

    # The scope that the lookup was asked about, which names the name.
    # None for a module, which ``Resolver.find_module`` finds.
    node: Base | None = None


class Unknown(Enum):
    """
    The meaning of a name that the sources do not show: an INCLUDE line, or a
    module that no source holds, may give it any.

    A name that two USE statements bring from two entities, and one that a
    USE statement lists where the sources show nothing of that name, have it
    too.
    """

    UNKNOWN = "unknown"


UNKNOWN = Unknown.UNKNOWN


class Origins(NamedTuple):
    """
    Each meaning that a name may have.

    The resolver finds UNKNOWN where modules that no source holds may bring
    the name: these tell what it may be.

    After ``use mpi`` and ``use grid``, where ``grid`` declares ``dx``, ``dx``
    may be ``Declared("grid", "dx")`` or a name of ``mpi``.
    """

    # What the scopes and the modules of the sources may mean by it.
    declared: tuple[Declared, ...] = ()

    # The names that its intrinsic modules (see ``uses.INTRINSIC_MODULES``)
    # may give it there: ``c_loc`` for ``use iso_c_binding, only: at => c_loc``.
    intrinsic: frozenset[str] = frozenset()

    # The other modules that no source holds and that may bring it, by their
    # names.
    outside: frozenset[str] = frozenset()

    # Whether one of those modules may bring it in a scope inside the one
    # where ``declared`` names it, where its name hides that declared one.
    hidden: bool = False

    def is_empty(self) -> bool:
        """Tell whether the name may have no meaning here."""
        return not (self.declared or self.intrinsic or self.outside)

    def join(self, other: Origins) -> Origins:
        """Join the meanings of here and of ``other``."""
        # A node of the parser is no key: keep each meaning once by the
        # identity of its scope.
        declared = {
            (found.module, found.name, id(found.node)): found
            for found in (*self.declared, *other.declared)
        }
        return Origins(
            tuple(declared.values()),
            self.intrinsic | other.intrinsic,
            self.outside | other.outside,
            self.hidden or other.hidden,
        )


# What a name means: where it is declared, a meaning that the sources do not
# show, or None where no scope names it.
Resolution = Declared | Unknown | None


class UsedModule(Protocol):
    """
    What a USE statement says of its module: ``Import``, ``Brought`` and
    ``uses.UseStatement`` all say it.
    """

    @property
    def module(self) -> str: ...

    @property
    def nature(self) -> str: ...


class _Kept[Value](NamedTuple):
    """What was read of a node, and a weak reference to the node."""

    node: weakref.ReferenceType[Base]
    value: Value


class NodeCache[Value]:
    """
    What ``read`` gives for the nodes asked about last, by node.

    It keeps no node alive: a tree that nothing else holds is freed.
    """

    def __init__(self, read: Callable[[Base], Value]):
        self._read = read
        self._kept: OrderedDict[int, _Kept[Value]] = OrderedDict()

    def read(self, node: Base) -> Value:
        """Read what ``read`` gives for ``node``, the first time it is asked."""
        key = id(node)
        kept = self._kept.get(key)
        if kept is not None and kept.node() is node:
            self._kept.move_to_end(key)
            return kept.value

        value = self._read(node)
        self._kept[key] = _Kept(weakref.ref(node), value)
        if len(self._kept) > _KEPT_NODES:
            self._kept.popitem(last=False)
        return value


class _Module(NamedTuple):
    """What a module names, and what it lets the scopes that use it see."""

    names: ScopeNames
    access: Access


def _names_without_declaring(module: _Module, name: str) -> bool:
    """
    Tell whether a module names ``name`` where it neither declares it nor
    brings it: a PUBLIC or PRIVATE statement, or a NAMELIST group, makes it a
    variable of the module.
    """
    return name in module.access.named or name in module.names.listed


class Resolver:
    """
    The modules of a project's sources, and what a name means in a scope of
    them.

    A module is read the first time that a lookup leads into it.
    What the resolver keeps of a module is what it names, not its tree: one
    may answer for the whole of a preparation.
    """

    def __init__(
        self,
        find_module_node: Callable[[str], Base | None],
        outside_patterns: Iterable[str] | None = None,
    ):
        # The node of the module of a lower-case name, or None where no source
        # holds one.
        self._find_module_node = find_module_node

        # The patterns of the names that a module that no source holds may
        # bring by a USE statement that lists none, in lower case: ``mpi_*``
        # (see ``change_summaries.summarize_changes``).
        # None where the resolver does not know them: it may bring any name.
        self._outside_patterns = (
            None
            if outside_patterns is None
            else tuple(pattern.lower() for pattern in outside_patterns)
        )

        # Whether a source holds each module, by its name.
        self._held: dict[str, bool] = {}

        # What each module names and lets the scopes that use it see, by its
        # name.
        self._modules: dict[str, _Module] = {}

        self._scope_names = NodeCache(_read_scope_names)

        # What a USE statement of each module brings as each name, and whether
        # it may bring names that the sources do not show, once asked.
        self._offered: dict[tuple[str, str, bool], Resolution] = {}
        self._unknown: dict[str, bool] = {}

    @classmethod
    def read(
        cls, texts: Iterable[str], outside_patterns: Iterable[str] | None = None
    ) -> Resolver:
        """
        Make the resolver of the modules that the sources ``texts`` hold, each
        parsed when a lookup first leads into it.

        ``outside_patterns`` are the patterns of the only names that a module
        that no source holds brings: ``MPI_*`` (see
        ``change_summaries.summarize_changes``). Where they are not given, it
        may bring any.
        """
        holding = map_held_modules({text: text for text in texts})

        def find_module_node(module: str) -> Base | None:
            if module not in holding:
                return None

            # The whole source: the tree of a text that the passes read is
            # parsed once.
            for item in parse_fortran(holding[module][0]).content:
                if (
                    kind_of(item) == "Module"
                    and get_module_name(item) == module
                ):
                    return item
            return None

        return cls(find_module_node, outside_patterns)

    def find_module(self, module: str) -> Base | None:
        """
        Find the node of ``module``; None where no source of the project holds
        it.
        """
        node = self._find_module_node(module)
        self._held[module] = node is not None
        return node

    def _holds(self, module: str) -> bool:
        """Tell whether a source of the project holds ``module``."""
        if module not in self._held:
            self.find_module(module)
        return self._held[module]

    def find_used(self, used: UsedModule) -> Base | None:
        """
        Find the node of the module of the sources that a USE statement means.

        Returns None where the statement says INTRINSIC (see
        ``uses.may_mean_source``), and where no source holds the module.
        """
        return (
            self.find_module(used.module)
            if may_mean_source(used.nature)
            else None
        )

    def _uses_held(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement means a module that a source holds (see
        ``find_used``).
        """
        return may_mean_source(used.nature) and self._holds(used.module)

    def means_intrinsic_module(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement means an intrinsic module of the
        standard, not one that a source holds (see
        ``uses.is_intrinsic_module``).
        """
        return not self._uses_held(used) and is_intrinsic_module(
            used.module, used.nature
        )

    def may_bring_any_name(self, used: UsedModule) -> bool:
        """
        Tell whether a USE statement without ONLY may bring any name: one of a
        module that no source holds and that is no intrinsic module.
        """
        return not self._uses_held(used) and not self.means_intrinsic_module(
            used
        )

    def find_scope_names(self, node: Base) -> ScopeNames:
        """Read what a scope names (see ``ScopeNames``)."""
        return self._scope_names.read(node)

    def _read_module(self, module: str) -> _Module | None:
        """
        Read what ``module`` names and lets the scopes that use it see; None
        where no source of the project holds it.
        """
        if module not in self._modules:
            node = self.find_module(module)
            if node is None:
                return None

            self._modules[module] = _Module(
                _read_scope_names(node), read_access(node)
            )
        return self._modules[module]

    def find_meaning(
        self, chain: Iterable[Base], name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what the lower-case ``name`` means in the first scope of
        ``chain``, which the scopes after it hold: a routine, then the routine
        or module around it, and so on.

        The innermost scope that names the name decides (see
        ``find_in_scope``).
        Where none does, a namelist object is an implicit variable of the
        innermost scope that lists it (see ``ScopeNames.listed``).
        """
        listing: Base | None = None
        for node in chain:
            found = self.find_in_scope(node, name, type_name=type_name)
            if found is not None:
                return found
            if listing is None and name in self.find_scope_names(node).listed:
                listing = node
        if listing is not None:
            return Declared(module=None, name=name, node=listing)
        return None

    def find_declared(
        self, chain: Iterable[Base], name: str, *, type_name: bool = False
    ) -> Declared | None:
        """
        Find where the lower-case ``name`` is declared in the first scope of
        ``chain``, as ``find_meaning`` finds it.

        Returns None where no scope names the name, and where the sources do
        not show what it means.
        """
        found = self.find_meaning(chain, name, type_name=type_name)
        return found if isinstance(found, Declared) else None

    def find_in_scope(
        self, node: Base, name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what a scope makes ``name``: what it names itself, else what its
        USE statements bring, else, where it includes a file, a meaning that
        the sources do not show.

        Returns None where the scope does not name the name: it means what an
        outer scope means by it.
        A namelist object that no USE statement brings is named by no scope
        here (see ``find_meaning``).
        A ``type_name`` is looked for past a generic interface of its name,
        which may give a derived type of another scope its constructor
        (Fortran 2018, 15.4.3.4.1).
        """
        return self._find_named_or_brought(
            self.find_scope_names(node),
            name,
            Declared(module=None, name=name, node=node),
            type_name=type_name,
        )

    def _find_named_or_brought(
        self,
        names: ScopeNames,
        name: str,
        own: Declared,
        *,
        type_name: bool,
    ) -> Resolution:
        """
        Find what a scope of ``names`` makes ``name``, as ``find_in_scope``
        does; ``own`` is the name declared in that scope.
        """
        constructor = (
            type_name and name in names.generics and name not in names.types
        )
        if name in names.named and not constructor:
            return own
        if name in names.undecided:
            return UNKNOWN

        found = self.find_brought(names.imports, name, type_name=type_name)
        if found is None and names.includes:
            return UNKNOWN
        return found

    def find_origins(self, chain: Iterable[Base], name: str) -> Origins | None:
        """
        Find each meaning that the lower-case ``name`` may have in the first
        scope of ``chain`` (see ``Origins``), looked for as ``find_meaning``
        does.

        A scope where only modules that no source holds may bring the name
        leaves it to the scopes around: they decide where those modules bring
        no such name.
        Where they do not, that name hides what a scope around declares (see
        ``Origins.hidden``).
        Returns None where the sources do not show what it may mean: an INCLUDE
        line, a VOLATILE statement, or a name that a USE statement lists
        where its module offers none.
        """
        origins = Origins()
        listing: Declared | None = None
        for node in chain:
            names = self.find_scope_names(node)
            own = Declared(module=None, name=name, node=node)
            found = self._find_origins_in(names, name, own, ())
            if found is None:
                return None

            if found.declared:
                return origins.join(found)._replace(
                    hidden=origins.hidden or bool(origins.outside)
                )
            origins = origins.join(found)
            if listing is None and name in names.listed:
                listing = own
        if listing is not None:
            return origins.join(Origins((listing,)))
        return origins

    def find_visible_declaration(
        self, chain: Iterable[Base], name: str
    ) -> Declared | None:
        """
        Find the one visible declaration of a variable in the sources.

        A valid reference cannot have two meanings in the same scope.
        An outside module used in an inner scope may hide the declaration.
        """
        origins = self.find_origins(chain, name)
        if origins is None or origins.hidden or len(origins.declared) != 1:
            return None

        return origins.declared[0]

    def find_brought_origins(
        self, imports: Iterable[Import], name: str
    ) -> Origins | None:
        """
        Find each meaning that USE statements may bring as ``name`` (see
        ``find_origins``).
        """
        return self._find_brought_origins(imports, name, ())

    def _find_origins_in(
        self,
        names: ScopeNames,
        name: str,
        own: Declared,
        seen: Sequence[str],
    ) -> Origins | None:
        """
        Find each meaning that a scope of ``names`` may give ``name`` (see
        ``find_origins``); ``own`` is the name declared in that scope.
        """
        if name in names.named:
            return Origins((own,))
        if name in names.undecided:
            return None

        found = self._find_brought_origins(names.imports, name, seen)
        if found is not None and found.is_empty() and names.includes:
            return None
        return found

    def _find_brought_origins(
        self, imports: Iterable[Import], name: str, seen: Sequence[str]
    ) -> Origins | None:
        """
        Find each meaning that USE statements may bring as ``name``, past the
        modules of ``seen`` (see ``find_origins``).
        """
        origins = Origins()
        for brought in list_brought_from(imports, name):
            module, original = brought.module, brought.original_name
            if self._uses_held(brought):
                found = (
                    Origins()
                    if module in seen
                    else self._find_offered_origins(
                        module, original, (*seen, module)
                    )
                )
            elif not self.means_intrinsic_module(brought):
                found = (
                    Origins(outside=frozenset({module}))
                    if brought.listed or self._may_bring_outside(original)
                    else Origins()
                )
            elif may_bring_intrinsic_name(module, original):
                found = Origins(intrinsic=frozenset({original}))
            else:
                found = Origins()

            if found is None or (found.is_empty() and brought.listed):
                return None
            origins = origins.join(found)
        return origins

    def _may_bring_outside(self, name: str) -> bool:
        """
        Tell whether a USE statement that lists no names may bring ``name``
        from a module that no source holds (see ``__init__``).
        """
        return self._outside_patterns is None or any(
            fnmatchcase(name, pattern) for pattern in self._outside_patterns
        )

    def _find_offered_origins(
        self, module: str, name: str, seen: Sequence[str]
    ) -> Origins | None:
        """
        Find each meaning that a USE statement of ``module``, one that the
        sources hold, may bring as ``name`` (see ``find_origins``).
        """
        read = self._read_module(module)
        if read is None:
            return Origins()
        if read.names.includes:
            return None
        if not read.access.shows(name):
            return Origins()

        own = Declared(module=module, name=name)
        found = self._find_origins_in(read.names, name, own, seen)
        if (
            found is not None
            and found.is_empty()
            and _names_without_declaring(read, name)
        ):
            return Origins((own,))
        return found

    def is_generic(self, found: Declared) -> bool:
        """
        Tell whether the scope that names a name gives it a generic interface.
        """
        if found.node is not None:
            return found.name in self.find_scope_names(found.node).generics

        module = self._read_module(found.module or "")
        return module is not None and found.name in module.names.generics

    def find_declaring_node(self, found: Declared) -> Base:
        """
        Find the node of the scope that names a name: the scope asked about,
        or the module.
        """
        node = (
            found.node
            if found.node is not None
            else self.find_module(found.module or "")
        )
        if node is None:
            raise ValueError(f"Expected a source to hold {found.module}")
        return node

    def list_namelist_objects(self, found: Declared) -> frozenset[str] | None:
        """
        List the objects of the namelist group that a scope names.

        They are named as that scope names them: ``k`` and ``x`` after
        ``namelist /settings/ k, x``.

        Returns None where the scope gives the name no namelist group.
        """
        return self.find_scope_names(
            self.find_declaring_node(found)
        ).namelists.get(found.name)

    def may_bring_unknown_names(self, imports: Iterable[Import]) -> bool:
        """
        Tell whether USE statements without ONLY may bring names that the
        sources do not show: those of a module that no source holds, of one
        that includes a file, or of one that passes such names on.
        """
        return any(
            self.may_bring_any_name(statement)
            or (
                self._uses_held(statement)
                and self._offers_unknown_names(statement.module)
            )
            for statement in imports
            if not statement.only
        )

    def _offers_unknown_names(self, module: str) -> bool:
        """
        Tell whether a USE statement of ``module``, one that the sources hold,
        may bring names that the sources do not show.

        A module that is PRIVATE by default passes on only the names that it
        lists.
        """
        if module not in self._unknown:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._unknown[module] = False

            read = self._read_module(module)
            self._unknown[module] = read is not None and (
                read.names.includes
                or (
                    read.access.public
                    and self.may_bring_unknown_names(read.names.imports)
                )
            )
        return self._unknown[module]

    def find_brought(
        self, imports: Iterable[Import], name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what USE statements bring as ``name``.

        A statement of a module that no source holds, and that is no intrinsic
        module, brings a name that it lists, and one that the patterns of
        ``__init__`` match: what the sources do not show.
        It brings no other name, which is looked for in the other statements
        and in an outer scope.
        One that lists the name decides, also where the sources do not show
        what the name is.
        An intrinsic module brings no name of the sources, only its own (see
        ``uses.may_bring_intrinsic_name``): any other name is looked for in an
        outer scope.
        Returns None where the statements bring no such name.
        """
        found: dict[tuple[str | None, str], Declared] = {}
        for brought in list_brought_from(imports, name):
            meaning = self._find_brought_by(brought, type_name=type_name)
            if meaning is UNKNOWN or (meaning is None and brought.listed):
                return UNKNOWN
            if meaning is not None:
                found[meaning.module, meaning.name] = meaning

        # Two entities of one name may stand side by side while the scope does
        # not name them.
        if len(found) > 1:
            return UNKNOWN
        return next(iter(found.values()), None)

    def _find_brought_by(
        self, brought: Brought, *, type_name: bool
    ) -> Resolution:
        """
        Find what one USE statement brings as a name, as ``find_brought``
        does.
        """
        module, name = brought.module, brought.original_name
        if self._uses_held(brought):
            return self._find_offered(module, name, type_name=type_name)
        if not self.means_intrinsic_module(brought):
            return (
                UNKNOWN
                if brought.listed or self._may_bring_outside(name)
                else None
            )
        return UNKNOWN if may_bring_intrinsic_name(module, name) else None

    def _find_offered(
        self, module: str, name: str, *, type_name: bool
    ) -> Resolution:
        """
        Find what a USE statement of ``module``, one that the sources hold,
        brings as ``name``: what the module means by the name, where it lets
        the scopes that use it see the name.

        A module that includes a file may bring any name.
        """
        key = module, name, type_name
        if key not in self._offered:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._offered[key] = None
            self._offered[key] = self._read_offered(
                module, name, type_name=type_name
            )
        return self._offered[key]

    def _read_offered(
        self, module: str, name: str, *, type_name: bool
    ) -> Resolution:
        """Read what ``_find_offered`` finds, the first time it is asked."""
        read = self._read_module(module)
        if read is None:
            return None
        if read.names.includes:
            return UNKNOWN
        if not read.access.shows(name):
            return None
        return self.find_within(module, name, type_name=type_name)

    def find_within(
        self, module: str, name: str, *, type_name: bool = False
    ) -> Resolution:
        """
        Find what ``module`` itself means by ``name``, public or not: what it
        names, or what its USE statements bring.

        A name that only a PUBLIC or PRIVATE statement or a namelist group of
        the module names is a variable of the module that no type declaration
        declares.
        Returns None where the sources hold no such module, and where it does
        not name the name.
        """
        read = self._read_module(module)
        if read is None:
            return None

        own = Declared(module=module, name=name)
        found = self._find_named_or_brought(
            read.names, name, own, type_name=type_name
        )
        if found is None and _names_without_declaring(read, name):
            return own
        return found

    def list_offered(self, module: str) -> frozenset[str]:
        """
        List the names that a USE statement of ``module`` without ONLY may
        bring: those that the module names or that its USE statements bring,
        where it lets the scopes that use it see them.

        A name of the list may still mean nothing that the sources show (see
        ``find_within``).
        """
        return self._list_offered(module, ())

    def _list_offered(self, module: str, seen: Sequence[str]) -> frozenset[str]:
        read = self._read_module(module)
        if read is None or module in seen:
            return frozenset()

        offered = {
            *read.names.named,
            *read.names.listed,
            *read.access.named,
            *list_listed_names(read.names.imports),
            *(
                name
                for used in list_whole_uses(read.names.imports)
                for name in self._list_offered(used, (*seen, module))
            ),
        }
        return frozenset(name for name in offered if read.access.shows(name))
