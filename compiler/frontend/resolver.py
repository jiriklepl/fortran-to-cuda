"""
What a name means in a scope of the sources: which scope gives it its meaning,
and the name it has there.

The frontend, the passes on the source text and the reader of **Named
constants** all ask this one resolver.
A name means what the innermost scope that names it says. A scope names what
its table holds (see ``list_named``), what its USE statements bring, and, where
it has an INCLUDE line, any name. In::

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
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from enum import Enum
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    get_result_name,
    get_routine_name,
    kind_of,
    list_access_names,
    list_attributes,
    list_children,
    list_declared_names,
    parse_fortran,
    read_access_spec,
    read_array_specs,
    read_generic_name,
    read_module_name,
    require_part,
)
from compiler.frontend.uses import (
    is_intrinsic_module,
    may_bring_intrinsic_name,
    may_mean_source,
    read_use_statement,
)

# The line that opens a module, with the module's name.
MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")

# The most tables of scopes other than the modules that a resolver keeps.
# A routine and its hosts are asked about many times in a row.
_KEPT_SCOPES = 64

# The nodes of routines that a scope writes after its CONTAINS.
_ROUTINES = frozenset({"Function_Subprogram", "Subroutine_Subprogram"})

# The statements that give each name of their list an attribute, and nothing
# else: ``volatile :: f`` names ``f``.
_LISTING = frozenset(
    {
        "Asynchronous_Stmt",
        "Intent_Stmt",
        "Optional_Stmt",
        "Protected_Stmt",
        "Value_Stmt",
        "Volatile_Stmt",
    }
)

# The statements that give names an array spec or storage, which
# ``syntax.read_array_specs`` reads.
_SHAPING = frozenset(
    {
        "Allocatable_Stmt",
        "Common_Stmt",
        "Dimension_Stmt",
        "Pointer_Stmt",
        "Target_Stmt",
    }
)


def list_held_modules(text: str) -> list[str]:
    """
    List the lower-case names of the modules that a source opens, in order.

    ``["kinds", "flow"]`` for a source that holds ``module kinds`` and then
    ``module flow``.
    """
    return [name.lower() for name in MODULE_LINE.findall(text)]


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
            is_public = read_access_spec(statement) == "public"
            listed = list_access_names(statement)
            if listed is None:
                public = is_public
            else:
                named |= dict.fromkeys(listed, is_public)
            continue

        if kind == "Type_Declaration_Stmt":
            _type_spec, attributes, entities = statement.items
            attributes = [str(item) for item in list_children(attributes)]
            declared = [str(item.items[0]).lower() for item in entities.items]
        elif kind in {"Procedure_Declaration_Stmt", "Derived_Type_Def"}:
            declaring_statement = (
                statement
                if kind == "Procedure_Declaration_Stmt"
                else require_part(statement, "Derived_Type_Stmt")
            )
            attributes = list_attributes(declaring_statement)
            declared = list_declared_names(declaring_statement)
        else:
            continue
        for attribute in attributes:
            if attribute.upper() in {"PUBLIC", "PRIVATE"}:
                named |= dict.fromkeys(declared, attribute.upper() == "PUBLIC")
    return Access(public, named)


def includes_file(node: Base) -> bool:
    """
    Tell whether a scope has an INCLUDE line of its own.

    In its specification part, the file may declare any name and, in a module,
    make any name public or private.
    After its CONTAINS, the file may write a routine of any name.
    """
    written = (
        item
        for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part")
        for item in list_children(find_part(node, part))
    )
    return any(
        kind_of(item) == "Include_Stmt"
        for item in (*walk(find_part(node, "Specification_Part")), *written)
    )


def _list_listed_names(listed: Base | None) -> list[str]:
    """
    List the lower-case names that a list of a statement holds as names alone.

    ``["a"]`` for the list of ``save :: a, /work/``: a COMMON block's name
    names no variable.
    """
    return [
        str(item).lower()
        for item in list_children(listed)
        if kind_of(item) == "Name"
    ]


def _read_first_name(node: Base) -> str:
    """
    Read the lower-case name that an object of a DATA or EQUIVALENCE statement
    begins with: ``b`` for ``b(i)`` and for ``b%c``.
    """
    return next(
        str(item).lower() for item in walk(node) if kind_of(item) == "Name"
    )


def _list_data_objects(statement: Base) -> Iterator[str]:
    """
    List the lower-case names of the variables that a DATA statement gives
    values.

    For ``data k /n/, (b(i), i = 1, n) /n*1.0/`` they are ``k`` and ``b``.
    """
    objects = [
        item
        for data_set in statement.items
        for item in data_set.data_stmt_object_list.items
    ]
    while objects:
        item = objects.pop()
        if kind_of(item) == "Data_Implied_Do":
            objects.extend(item.data_i_do_object_list.items)
        else:
            yield _read_first_name(item)


def _list_enumerators(definition: Base) -> Iterator[str]:
    """List the lower-case names of the enumerators of an ENUM definition."""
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
        for item in enumerators:
            yield str(
                find_part(item, "Name")
                if kind_of(item) == "Enumerator"
                else item
            ).lower()


def _list_named_by(statement: Base) -> Iterator[str]:
    """
    List the lower-case names that a statement of a specification part names:
    those it declares, or gives an attribute, a value or storage.

    It leaves out the names that it only reads, such as ``n`` in
    ``dimension a(n)`` or in ``parameter (m = n + 1)``.
    """
    kind = kind_of(statement)
    if kind == "Type_Declaration_Stmt":
        yield from (
            str(item.items[0]).lower() for item in statement.items[2].items
        )
    elif kind == "Derived_Type_Def":
        yield from list_declared_names(
            require_part(statement, "Derived_Type_Stmt")
        )
    elif kind == "Interface_Block":
        generic = read_generic_name(statement)
        if generic is not None:
            yield generic
        for body in statement.content:
            header = _find_header(body)
            if header is not None:
                yield get_routine_name(header)
    elif kind in {
        "Procedure_Declaration_Stmt",
        "External_Stmt",
        "Intrinsic_Stmt",
    }:
        yield from list_declared_names(statement)
    elif kind == "Parameter_Stmt":
        yield from (
            str(definition.items[0]).lower()
            for definition in statement.items[1].items
        )
    elif kind in {"Save_Stmt", "Bind_Stmt"} | _LISTING:
        yield from _list_listed_names(statement.items[-1])
    elif kind == "Data_Stmt":
        yield from _list_data_objects(statement)
    elif kind == "Enum_Def":
        yield from _list_enumerators(statement)
    elif kind in _SHAPING:
        yield from read_array_specs(statement)
    elif kind == "Equivalence_Stmt":
        for equivalence in statement.items[1].items:
            first, others = equivalence.items
            yield _read_first_name(first)
            yield from (_read_first_name(item) for item in others.items)


def _list_written(node: Base) -> Iterator[Base]:
    """List the routines that a scope writes after its CONTAINS."""
    for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part"):
        for item in list_children(find_part(node, part)):
            if kind_of(item) in _ROUTINES:
                yield item


def _list_entry_names(routine: Base) -> Iterator[str]:
    """
    List the lower-case names of the ENTRY statements of a routine.

    ``["second"]`` for a function that holds ``entry second(i)``.
    """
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
    for statement in statements:
        if kind_of(statement) == "Entry_Stmt":
            name, _dummies, _suffix = statement.items
            yield str(name).lower()


def _find_header(node: Base) -> Base | None:
    """
    Find the **Header** of a routine or of an interface body; None for any
    other node.
    """
    return find_part(node, "Subroutine_Stmt") or find_part(
        node, "Function_Stmt"
    )


def _list_header_names(node: Base) -> Iterator[str]:
    """
    List the lower-case names that a routine's **Header** gives: its **Dummy
    arguments** and, for a function, its result.
    """
    header = _find_header(node)
    if header is None:
        return

    yield from (str(item).lower() for item in list_children(header.items[2]))
    if kind_of(header) == "Function_Stmt":
        yield get_result_name(header)


class Table(NamedTuple):
    """
    What a module, a routine, a main program or a BLOCK construct names
    itself: the names it gives a meaning of its own, which hides what an outer
    scope means by them.

    Also the USE statements that may bring it other names, and whether it
    includes a file, which may bring any name.
    """

    # What its specification part declares, gives an attribute, a value or
    # storage (type declarations, attribute statements, PARAMETER, SAVE, DATA,
    # NAMELIST groups and objects, enumerators, interfaces, PROCEDURE,
    # EXTERNAL and INTRINSIC statements, derived types), the names of its
    # **Header**, the routines it writes and their ENTRY names.
    # A PUBLIC or PRIVATE statement names nothing: its names may be brought.
    named: frozenset[str]

    # Those it gives a meaning that is no variable: the routines it writes or
    # names, their ENTRY names, namelist groups and enumerators.
    not_variables: frozenset[str]

    # Those that a statement other than a type declaration or a DIMENSION
    # statement gives an attribute, a value or storage, such as ``k`` after
    # ``save :: k`` or ``data k /1/``.
    attributed: frozenset[str]

    imports: list[Import]
    includes: bool


# The statements of ``_list_named_by`` whose names are no variables.
_NO_VARIABLES = frozenset(
    {
        "Enum_Def",
        "External_Stmt",
        "Interface_Block",
        "Intrinsic_Stmt",
        "Procedure_Declaration_Stmt",
    }
)

# The statements of ``_list_named_by`` that give names more than a type and a
# shape.
_ATTRIBUTING = frozenset(
    {
        "Bind_Stmt",
        "Data_Stmt",
        "Equivalence_Stmt",
        "Parameter_Stmt",
        "Save_Stmt",
        *_LISTING,
        *(_SHAPING - {"Dimension_Stmt"}),
    }
)


def read_table(node: Base) -> Table:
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
    and ``inner`` are no variables, and the SAVE and NAMELIST statements give
    ``k`` an attribute.
    """
    named = set(_list_header_names(node))
    not_variables: set[str] = set()
    attributed: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        # The parser holds PARAMETER, DATA and ENTRY statements among the
        # IMPLICIT ones where they come first.
        for item in (
            list_children(statement)
            if kind_of(statement) == "Implicit_Part"
            else (statement,)
        ):
            kind = kind_of(item)
            if kind == "Namelist_Stmt":
                for group, objects in item.items:
                    not_variables.add(str(group).lower())
                    attributed.update(_list_listed_names(objects))
                continue

            names = set(_list_named_by(item))
            named |= names
            if kind in _NO_VARIABLES:
                not_variables |= names
            elif kind in _ATTRIBUTING:
                attributed |= names
    for routine in _list_written(node):
        not_variables.add(
            get_routine_name(
                require_part(
                    routine,
                    "Function_Stmt"
                    if kind_of(routine) == "Function_Subprogram"
                    else "Subroutine_Stmt",
                )
            )
        )
        not_variables.update(_list_entry_names(routine))
    named.update(_list_entry_names(node))
    return Table(
        frozenset(named | not_variables | attributed),
        frozenset(not_variables),
        frozenset(attributed),
        read_imports(node),
        includes_file(node),
    )


class Declared(NamedTuple):
    """
    The scope whose table names a name, and the name it has there.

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

# What a name means: where it is declared, a meaning that the sources do not
# show, or None where no scope names it.
Meaning = Declared | Unknown | None


class Resolver:
    """
    The modules of a project's sources, and what a name means in a scope of
    them.

    A module is read the first time that a lookup leads into it.
    What the resolver keeps of a module is what it names, not its tree: one
    may answer for the whole of a preparation.
    """

    def __init__(self, find_module_node: Callable[[str], Base | None]):
        # The node of the module of a lower-case name, or None where no source
        # holds one.
        self._find_module_node = find_module_node

        # Whether a source holds each module, by its name.
        self._held: dict[str, bool] = {}

        # What each module names and lets the scopes that use it see, by its
        # name.
        self._module_tables: dict[str, Table] = {}
        self._access: dict[str, Access] = {}

        # What the scopes asked about last name, by their ``id``, each with the
        # node that keeps the ``id`` its own.
        self._tables: OrderedDict[int, tuple[Base, Table]] = OrderedDict()

        # What a USE statement of each module brings as each name, once asked.
        self._offered: dict[tuple[str, str], Meaning] = {}

    @classmethod
    def read(cls, texts: Iterable[str]) -> Resolver:
        """
        Make the resolver of the modules that the sources ``texts`` hold, each
        parsed when a lookup first leads into it.
        """
        opened: dict[str, str] = {}
        for text in texts:
            for module in list_held_modules(text):
                opened.setdefault(module, text)

        def find_module_node(module: str) -> Base | None:
            text = opened.get(module)

            # The whole source: the tree of a text that the passes read is
            # parsed once.
            for item in parse_fortran(text).content if text is not None else ():
                if (
                    kind_of(item) == "Module"
                    and read_module_name(item) == module
                ):
                    return item
            return None

        return cls(find_module_node)

    def find_module(self, module: str) -> Base | None:
        """
        Find the node of ``module``; None where no source of the project holds
        it.
        """
        node = self._find_module_node(module)
        self._held[module] = node is not None
        return node

    def holds(self, module: str) -> bool:
        """Tell whether a source of the project holds ``module``."""
        if module not in self._held:
            self.find_module(module)
        return self._held[module]

    def find_used(self, module: str, nature: str) -> Base | None:
        """
        Find the node of the module of the sources that a USE statement of
        ``module`` means.

        ``nature`` is that of the statement (see ``Import``).
        Returns None where the statement says INTRINSIC (see
        ``uses.may_mean_source``), and where no source holds the module.
        """
        return self.find_module(module) if may_mean_source(nature) else None

    def uses_held(self, module: str, nature: str) -> bool:
        """
        Tell whether a USE statement of ``module`` means a module that a
        source holds (see ``find_used``).
        """
        return may_mean_source(nature) and self.holds(module)

    def means_intrinsic_module(self, module: str, nature: str) -> bool:
        """
        Tell whether a USE statement of ``module`` means an intrinsic module
        of the standard, not one that a source holds (see
        ``uses.is_intrinsic_module``).
        """
        return not self.uses_held(module, nature) and is_intrinsic_module(
            module, nature
        )

    def may_bring_any_name(self, module: str, nature: str) -> bool:
        """
        Tell whether a USE statement of ``module`` without ONLY may bring any
        name: one of a module that no source holds and that is no intrinsic
        module.
        """
        return not self.uses_held(
            module, nature
        ) and not self.means_intrinsic_module(module, nature)

    def read_table(self, node: Base) -> Table:
        """Read what a scope names, the first time it is asked about."""
        key = id(node)
        if key in self._tables:
            self._tables.move_to_end(key)
            return self._tables[key][1]

        table = read_table(node)
        self._tables[key] = node, table
        if len(self._tables) > _KEPT_SCOPES:
            self._tables.popitem(last=False)
        return table

    def read_module_table(self, module: str) -> Table | None:
        """
        Read what ``module`` names; None where no source of the project holds
        it.
        """
        if module not in self._module_tables:
            node = self.find_module(module)
            if node is None:
                return None

            self._module_tables[module] = read_table(node)
            self._access[module] = read_access(node)
        return self._module_tables[module]

    def read_access(self, module: str) -> Access:
        """
        Read what ``module`` lets the scopes that use it see: nothing where no
        source holds it.
        """
        if self.read_module_table(module) is None:
            return Access(False, {})
        return self._access[module]

    def shows(self, module: str, name: str) -> bool:
        """
        Tell whether ``module``, one that the sources hold, lets the scopes
        that use it see ``name``.
        """
        return self.read_access(module).shows(name)

    def find_meaning(self, chain: Iterable[Base], name: str) -> Meaning:
        """
        Find what the lower-case ``name`` means in the first scope of
        ``chain``, which the scopes after it hold: a routine, then the routine
        or module around it, and so on.

        The innermost scope that names the name decides (see
        ``find_in_scope``).
        """
        for node in chain:
            found = self.find_in_scope(node, name)
            if found is not None:
                return found
        return None

    def find_in_scope(self, node: Base, name: str) -> Meaning:
        """
        Find what a scope makes ``name``: what its table names, else what its
        USE statements bring, else, where it includes a file, a meaning that
        the sources do not show.

        Returns None where the scope does not name the name: it means what an
        outer scope means by it.
        """
        table = self.read_table(node)
        if name in table.named:
            return Declared(None, name, node)

        found = self.find_brought(table.imports, name)
        if found is None and table.includes:
            return UNKNOWN
        return found

    def find_brought(self, imports: Iterable[Import], name: str) -> Meaning:
        """
        Find what USE statements bring as ``name``.

        A statement of a module that no source holds, and that is no intrinsic
        module, may bring any name, as one of a module that includes a file
        may.
        One that lists the name decides, also where the sources do not show
        what the name is.
        An intrinsic module brings no name of the sources, only its own (see
        ``uses.may_bring_intrinsic_name``): any other name is looked for in an
        outer scope.
        Returns None where the statements bring no such name.
        """
        found: dict[tuple[str | None, str], Declared] = {}
        for brought in list_brought_from(imports, name):
            meaning = self._find_brought_by(brought)
            if meaning is UNKNOWN or (meaning is None and brought.listed):
                return UNKNOWN
            if meaning is not None:
                found[meaning.module, meaning.name] = meaning

        # Two entities of one name may stand side by side while the scope does
        # not name them.
        if len(found) > 1:
            return UNKNOWN
        return next(iter(found.values()), None)

    def _find_brought_by(self, brought: Brought) -> Meaning:
        """
        Find what one USE statement brings as a name, as ``find_brought``
        does.
        """
        module, name = brought.module, brought.original_name
        if self.uses_held(module, brought.nature):
            return self.find_offered(module, name)
        if not self.means_intrinsic_module(module, brought.nature):
            return UNKNOWN
        return UNKNOWN if may_bring_intrinsic_name(module, name) else None

    def find_offered(self, module: str, name: str) -> Meaning:
        """
        Find what a USE statement of ``module``, one that the sources hold,
        brings as ``name``: what the module means by the name, where it lets
        the scopes that use it see the name.

        A module that includes a file may bring any name.
        """
        key = module, name
        if key not in self._offered:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._offered[key] = None

            table = self.read_module_table(module)
            self._offered[key] = (
                None
                if table is None
                else UNKNOWN
                if table.includes
                else self.find_within(module, name)
                if self.shows(module, name)
                else None
            )
        return self._offered[key]

    def find_within(self, module: str, name: str) -> Meaning:
        """
        Find what ``module`` itself means by ``name``, public or not: what its
        table names, or what its USE statements bring.

        A name that only a PUBLIC or PRIVATE statement of the module names is a
        variable of the module that no type declaration declares.
        Returns None where the sources hold no such module, and where it does
        not name the name.
        """
        table = self.read_module_table(module)
        if table is None:
            return None
        if name in table.named:
            return Declared(module, name)

        found = self.find_brought(table.imports, name)
        if found is None and table.includes:
            return UNKNOWN
        if found is None and name in self.read_access(module).named:
            # Only a PUBLIC or PRIVATE statement names it.
            return Declared(module, name)
        return found

    def list_offered(self, module: str) -> frozenset[str]:
        """
        List the names that a USE statement of ``module`` without ONLY may
        bring: those that the module names or that its USE statements bring,
        where it lets the scopes that use it see them.

        A name of the list may still mean nothing that the sources show (see
        ``find_offered``).
        """
        return self._list_offered(module, ())

    def _list_offered(self, module: str, seen: Sequence[str]) -> frozenset[str]:
        table = self.read_module_table(module)
        if table is None or module in seen:
            return frozenset()

        access = self.read_access(module)
        names = {
            *table.named,
            *access.named,
            *(
                local
                for statement in table.imports
                for local in statement.names
            ),
            *(
                offered
                for statement in table.imports
                if not statement.only
                for offered in self._list_offered(
                    statement.module, (*seen, module)
                )
            ),
        }
        return frozenset(name for name in names if access.shows(name))
