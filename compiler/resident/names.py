"""
What the names in a procedure stand for: its own declarations, its hosts', and
those of the modules it uses.

The passes that rewrite statements ask whether a name is a scalar or an array,
of which rank, and with which attributes. ``Names`` answers for one procedure
from the project's sources; ``Unchanged`` says why something cannot be told,
and with it why a statement stays as it is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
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
    read_reference_name,
    require_part,
)
from compiler.frontend.uses import (
    is_intrinsic_module,
    may_mean_source,
    read_use_statement,
)
from compiler.resident.editing import find_top_level_parts
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    TypeDeclaration,
    collect_escaping_names,
    list_dummy_names,
    list_names_in,
    list_written_in,
    normalize,
    read_declarations,
    read_entity_name,
    read_heading,
    read_routine_name,
)

# Intrinsic functions whose result for arrays is the function of each element.
ELEMENTAL = frozenset(
    {
        "abs",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "min",
        "max",
        "mod",
        "modulo",
        "sign",
        "real",
        "dble",
        "int",
        "nint",
        "floor",
        "ceiling",
        "aint",
        "anint",
        "dim",
        "merge",
        "conjg",
        "aimag",
        "cmplx",
        "btest",
        "iand",
        "ior",
        "ieor",
        "not",
        "ishft",
        "ibset",
        "ibclr",
        "ibits",
    }
)

# Statements that give a name a shape or storage outside its type declaration.
ELSEWHERE = frozenset(
    {
        "Dimension_Stmt",
        "Allocatable_Stmt",
        "Pointer_Stmt",
        "Target_Stmt",
        "Common_Stmt",
        "Equivalence_Stmt",
    }
)

# The statements of ``ELSEWHERE`` that may give a name an array spec.
_SHAPING = ELSEWHERE - {"Equivalence_Stmt"}

# A generic interface that may give an intrinsic operator, or assignment, a
# routine of its own.
_REDEFINING = re.compile(r"(?i)\b(?:operator|assignment)\s*\(")

# The line that opens a module, with the module's name.
MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")

# What makes a variable more than storage of one call of its routine, besides
# keeping its value from call to call (see ``Names.keeps_value``).
_LASTING = re.compile(r"\b(allocatable|pointer|target)\b")

# What lets a pointer reach a variable.
_POINTED = re.compile(r"\b(pointer|target)\b")

# The type of an object of a derived type, as a normalized declaration writes
# it, with the name of the type.
_DERIVED = re.compile(r"(?:type|class)\((\w+)\)")

# An intrinsic type, as a normalized declaration starts with it.
_INTRINSIC_TYPE = re.compile(
    r"(?:integer|real|doubleprecision|complex|doublecomplex|logical|character)"
    r"(?![a-z0-9_])"
)

# The expressions of operations that the sources define, such as ``.twice. x``:
# they call routines that no name in them shows.
DEFINED_OPERATIONS = frozenset({"Expr", "Level_1_Expr"})

# The references that call a function whatever their names are: those that
# cannot be an element, such as ``f()``, ``f(x = 1)`` or ``t%f()``.
CALL_REFERENCES = frozenset({"Structure_Constructor", "Function_Reference"})

# The nodes by which an expression calls a function whatever its names are.
ALWAYS_CALLING = CALL_REFERENCES | DEFINED_OPERATIONS


class Located(NamedTuple):
    """Where a name is declared, and its declaration."""

    # The module that declares the name.
    # None for a name of the routine or of its hosts.
    module: str | None

    declaration: Declaration


def _read_type_name(located: Located) -> str | None:
    """
    Read the lower-case name of the derived type of what ``located`` locates.

    ``holder`` for what ``type(holder) :: h`` declares, and None for a variable
    of an intrinsic type.
    """
    typed = _DERIVED.fullmatch(normalize(located.declaration.dtype))
    return None if typed is None else typed[1]


class Named(NamedTuple):
    """
    What the innermost scope that names a name makes it: where its type
    declaration is, and whether it is an array.
    """

    # The type declaration, and the module that holds it (see ``Located``).
    # None where no type declaration tells what the name is: a routine, a
    # variable that another statement shapes or stores, a dummy argument
    # without one, or a name that a module the sources do not show may bring.
    located: Located | None

    is_array: bool

    # The type spec of its type declaration, also where ``located`` is None for
    # a variable that another statement shapes or stores.
    # None where the scope gives it no type declaration.
    type_spec: str | None = None


class Reach(Enum):
    """
    What besides a routine's own statements may change a variable while the
    routine runs.
    """

    # Nothing: a named constant, or a dummy argument or a variable of the
    # routine that lives for one call, which no other name shares and no
    # internal routine names.
    NOTHING = "nothing"

    # A call that does not name it: a variable of a module or a host, a saved
    # one, which a call of the routine itself reaches, or one that an internal
    # routine names.
    CALLS = "calls"

    # A call, or another name of its storage: a pointer, a target, a variable
    # in COMMON or EQUIVALENCE, or one that no type declaration shows.
    ANYTHING = "anything"


class Entity(NamedTuple):
    """
    What a name stands for: the module that declares it and the name it has
    there.

    ``p`` stands for ``Entity("sizes", "nx")`` after
    ``use sizes, only: p => nx``.
    """

    # None for a name of the routine or of its hosts.
    module: str | None

    name: str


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


class DerivedType(NamedTuple):
    """
    What a derived type declares of its components, and the lower-case name of
    the type it extends, if any.
    """

    components: dict[str, Declaration]
    parent: str | None


class Meaning[Offered: (Declaration, DerivedType)](NamedTuple):
    """
    What a scope means by a name, a declaration or a derived type, and the
    module that holds it.
    """

    # None for a name of the routine or of its hosts.
    module: str | None

    value: Offered


class _Scope(NamedTuple):
    """
    What a module, a routine or a BLOCK construct declares and brings.

    A variable that a statement other than its type declaration shapes or
    stores is None: nothing is told of it.
    One that only a DIMENSION statement shapes has the statement's bounds.
    A routine that the scope writes or names is None too, and so is any other
    name that it declares (see ``_collect_declared_otherwise``).
    """

    variables: dict[str, Declaration | None]
    imports: list[Import]
    types: dict[str, DerivedType]

    # The name of the module, in lower case.
    # None for a routine or a BLOCK construct.
    module: str | None

    # The names it makes arrays: by a type declaration, or by another statement
    # that gives an array spec, such as ``dimension w(8)``.
    arrays: frozenset[str]

    # The names of a routine's dummy arguments and, for a function, of its
    # result, which need no type declaration.
    header_names: frozenset[str]

    # The type spec that the type declaration of each name gives, also of a
    # name that ``variables`` tells nothing of.
    type_specs: dict[str, str]

    # Whether it includes a file, which may give any name (see
    # ``includes_file``).
    includes: bool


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
            declaration = TypeDeclaration.read(statement)
            attributes = declaration.attributes
            declared = [read_entity_name(item) for item in declaration.entities]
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


def compute_once[Key, Value](
    cache: dict[Key, Value],
    key: Key,
    *,
    provisional: Value,
    compute: Callable[[], Value],
) -> Value:
    """
    Compute the value of ``key`` once, and keep it in ``cache``.

    While ``compute`` runs, ``key`` holds ``provisional``: what a computation
    that comes back to the same key gets, through a recursive function or a
    module that uses itself.
    """
    if key not in cache:
        cache[key] = provisional
        cache[key] = compute()
    return cache[key]


class Unchanged(Exception):
    """Why a statement stays as it is."""


def list_subscripts(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return (
        list(listed.items)
        if kind_of(listed) == "Section_Subscript_List"
        else [listed]
    )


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


def _read_elsewhere(node: Base) -> dict[str, dict[str, Base | None]]:
    """
    Read what the statements of ``ELSEWHERE`` in a scope give each name.

    Each lower-case name has the array spec, or None, that a statement of each
    kind gives it.
    For ``dimension w(8)`` and ``target :: w, t``::

        {"w": {"Dimension_Stmt": 8, "Target_Stmt": None},
         "t": {"Target_Stmt": None}}

    Every name in an EQUIVALENCE statement counts, without an array spec.
    The name of a COMMON block names no variable.
    """
    found: dict[str, dict[str, Base | None]] = {}
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind in _SHAPING:
            given = read_array_specs(statement)
        elif kind in ELSEWHERE:
            given = dict.fromkeys(
                str(name).lower()
                for name in walk(statement)
                if kind_of(name) == "Name"
            )
        else:
            continue

        for name, spec in given.items():
            found.setdefault(name, {})[kind] = spec
    return found


def _join_elsewhere(
    declared: Declaration | None, given: Mapping[str, Base | None]
) -> Declaration | None:
    """
    Join what a type declaration says of a name with what the statements of
    ``ELSEWHERE`` give it (see ``_read_elsewhere``).

    A DIMENSION statement alone adds its bounds: ``real :: w`` and
    ``dimension w(8)`` say what ``real :: w(8)`` says.
    Returns None for a name that another statement shapes or stores, and for
    one without a type declaration: nothing is told of it.
    """
    if declared is None or set(given) != {"Dimension_Stmt"}:
        return None

    return declared._replace(bounds=normalize(given["Dimension_Stmt"]))


def read_derived_types(node: Base) -> dict[str, DerivedType]:
    """
    Read the derived types that a scope defines, by lower-case name.

    They are those its specifications define.
    """
    found: dict[str, DerivedType] = {}
    for definition in list_children(find_part(node, "Specification_Part")):
        if kind_of(definition) != "Derived_Type_Def":
            continue

        statement = require_part(definition, "Derived_Type_Stmt")
        extended = re.search(
            r"(?i)\bextends\s*\(\s*(\w+)\s*\)", str(statement.items[0] or "")
        )
        found[str(statement.items[1]).lower()] = DerivedType(
            read_declarations(definition),
            extended[1].lower() if extended else None,
        )
    return found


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


class Modules:
    """
    What the modules of a project declare, read from their sources when a name
    is looked for.
    """

    # What each module looked for declares and brings.
    # None for one that no source of the project holds.
    read: dict[str, _Scope | None]

    # What each module held lets the scopes that use it see.
    access: dict[str, Access]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read, self.access = own, others, {}, {}

        # Whether each routine, by its node, and each module, by its name, the
        # nature of its USE statement and whether it is accessible, may give an
        # operator, assignment or finalization a routine.
        self._redefining: dict[int, bool] = {}
        self._modules_redefining: dict[tuple[str, str, bool], bool] = {}

    @cached_property
    def _opened(self) -> dict[str, list[str]]:
        """
        The texts that open a module of each lower-case name: this source alone
        where it does, else the others.
        """
        opened: dict[str, list[str]] = {}
        mine = {name.lower() for name in MODULE_LINE.findall(self.own)}
        for name in mine:
            opened[name] = [self.own]
        for text in self.others:
            for name in dict.fromkeys(
                name.lower() for name in MODULE_LINE.findall(text)
            ):
                if name not in mine:
                    opened.setdefault(name, []).append(text)
        return opened

    def find_module(self, module: str) -> Base | None:
        """
        Find the node of ``module`` in the project's sources.

        Returns None for a module that no source of the project holds.
        """
        for text in self._opened.get(module, ()):
            # The whole source: the tree of a text that the passes read is
            # parsed once.
            for item in parse_fortran(text).content:
                if (
                    kind_of(item) == "Module"
                    and read_module_name(item) == module
                ):
                    return item
        return None

    def read_module(self, module: str) -> _Scope | None:
        """
        Read what ``module`` declares and brings, and what it lets the scopes
        that use it see, the first time it is looked for.

        Returns None for a module that no source of the project holds.
        """
        if module not in self.read:
            node = self.find_module(module)
            self.read[module] = None if node is None else _read_scope(node)
            if node is not None:
                self.access[module] = read_access(node)
        return self.read[module]

    def find_used(self, module: str, nature: str) -> Base | None:
        """
        Find the node of the module of the sources that a USE statement means.

        ``nature`` is that of the statement (see ``Import``).
        Returns None where the statement says INTRINSIC (see
        ``uses.may_mean_source``), and where no source holds the module.
        """
        return self.find_module(module) if may_mean_source(nature) else None

    def read_used(self, brought: Brought) -> _Scope | None:
        """
        Read the module of the sources that a USE statement brings a name from
        (see ``read_module``).

        Returns None where ``find_used`` finds no module.
        """
        if not may_mean_source(brought.nature):
            return None

        return self.read_module(brought.module)

    def shows(self, module: str, name: str) -> bool:
        """
        Tell whether ``module``, one that the sources hold, lets the scopes that
        use it see ``name``.
        """
        if self.read_module(module) is None:
            return False

        return self.access[module].shows(name)

    def may_redefine(self, routine: Procedure) -> bool:
        """
        Tell whether a routine that no name shows may be called in ``routine``.

        An intrinsic operator or an assignment may call one where a generic
        interface for it is accessible: defined in the routine or a host, or
        brought by their USE statements.
        A derived type binds such an interface wherever its objects are, so a
        binding in any module used on the way counts too, and so does a module
        that the sources do not hold.
        A FINAL binding counts as well: an assignment calls its routine on the
        object it replaces, and a return on each local object.
        """
        key = id(routine.node)
        if key not in self._redefining:
            self._redefining[key] = any(
                self._redefines(node, accessible=True)
                for node in (routine.node, *routine.hosts)
            )
        return self._redefining[key]

    def _redefines(self, node: Base, accessible: bool) -> bool:
        """
        Tell whether a scope gives an operator, assignment or finalization a
        routine.

        It does by a binding of a derived type it defines, by a generic
        interface for an operator or assignment, or through a module it uses.
        Where the scope is not ``accessible`` from the one asked about, only the
        bindings of derived types count.
        """
        specification = find_part(node, "Specification_Part")
        for item in walk(specification) if specification is not None else ():
            kind = kind_of(item)
            if kind == "Use_Stmt":
                statement = read_use_statement(item)
                only = statement.only
                if (accessible and only and _REDEFINING.search(str(item))) or (
                    self._module_redefines(
                        statement.module,
                        statement.nature,
                        accessible and not only,
                    )
                ):
                    return True
            elif kind == "Final_Binding" or (
                (
                    kind == "Generic_Binding"
                    or (kind == "Interface_Stmt" and accessible)
                )
                and _REDEFINING.search(str(item))
            ):
                return True
        return False

    def _module_redefines(
        self, module: str, nature: str, accessible: bool
    ) -> bool:
        """
        Tell whether a module gives an operator, assignment or finalization a
        routine.

        ``nature`` is that of the USE statement (see ``Import``).
        """

        def read_redefines() -> bool:
            node = self.find_used(module, nature)
            if node is None:
                return not is_intrinsic_module(module, nature)

            return self._redefines(node, accessible)

        # A module that uses itself, on the way, is taken to.
        return compute_once(
            self._modules_redefining,
            (module, nature, accessible),
            provisional=True,
            compute=read_redefines,
        )

    def holds(self, imports: Iterable[Import], name: str) -> bool:
        """
        Tell whether USE statements bring ``name`` from a module that the
        sources hold, as anything: a variable, a derived type or a routine.
        """
        return self.find_origin(imports, name) is not None

    def find_origin(
        self, imports: Iterable[Import], name: str, seen: tuple[str, ...] = ()
    ) -> Entity | None:
        """
        Find what USE statements bring as ``name``: the module of the sources
        that declares it, and the name it has there.

        Two names that USE statements bring for one variable of a module, as
        ``use sizes, only: p => nx`` beside ``nx``, find the same.
        Returns None where they bring nothing that the sources show.
        """
        for brought in list_brought_from(imports, name):
            module, original_name = brought.module, brought.original_name
            offer = self.read_used(brought)
            if (
                offer is None
                or module in seen
                or not self.shows(module, original_name)
            ):
                continue
            if original_name in offer.variables or original_name in offer.types:
                return Entity(module, original_name)

            found = self.find_origin(
                offer.imports, original_name, (*seen, module)
            )
            if found is not None:
                return found
        return None

    def find_offered[Offered: (Declaration, DerivedType)](
        self,
        module: str,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> Meaning[Offered] | None:
        """
        Find what ``module`` offers as ``name`` in ``table``: what the module
        means by the name (see ``find_within``), where it lets the scopes that
        use it see the name.

        ``seen`` are the modules that were asked on the way.
        """
        if module in seen or not self.shows(module, name):
            return None

        return self.find_within(module, name, table, seen)

    def find_within[Offered: (Declaration, DerivedType)](
        self,
        module: str,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> Meaning[Offered] | None:
        """
        Find what ``module`` itself means by ``name`` in ``table``, public or
        not: what it declares, or what its USE statements bring.

        ``table`` gives the variables or the derived types of a module; ``seen``
        are the modules that were asked on the way.
        Returns None if unknown.
        """
        offer = self.read_module(module)
        if offer is None:
            return None

        if name in table(offer):
            found = table(offer)[name]
            return None if found is None else Meaning(module, found)

        return self.find_brought(offer.imports, name, table, (*seen, module))

    def locate_within(self, module: str, name: str) -> Located | None:
        """
        Locate the variable ``name`` as ``module`` itself sees it, as
        ``Names.locate`` does in a routine (see ``find_within``).
        """
        found = self.find_within(module, name, lambda offer: offer.variables)
        return None if found is None else Located(found.module, found.value)

    def find_variable_within(self, module: str, name: str) -> Entity | None:
        """
        Find the variable of a module that ``name`` means in ``module`` itself.

        It is one that the module declares, or one that its USE statements
        bring, as ``Names.find_module_variable`` finds in a routine.
        Returns None where the sources do not say.
        """
        offer = self.read_module(module)
        if offer is None:
            return None

        if offer.variables.get(name) is not None:
            return Entity(module, name)
        if name in offer.variables or name in offer.types:
            return None
        return self.find_origin(offer.imports, name)

    def find_brought[Offered: (Declaration, DerivedType)](
        self,
        imports: Iterable[Import],
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> Meaning[Offered] | None:
        """
        Find what ``name`` is in the modules that USE statements bring it from.

        ``imports`` are the USE statements; the other arguments and the result
        are those of ``find_offered``.
        """
        for brought in list_brought_from(imports, name):
            if not may_mean_source(brought.nature):
                continue

            found = self.find_offered(
                brought.module, brought.original_name, table, seen
            )
            if found is not None:
                return found
        return None


def _collect_routines_named(node: Base) -> set[str]:
    """
    Collect the lower-case names that a scope gives routines it does not write.

    They are the generic names and bodies of its interface blocks, and what its
    PROCEDURE, EXTERNAL and INTRINSIC statements declare.
    """
    found: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Interface_Block":
            generic = read_generic_name(statement)
            found |= {generic} if generic is not None else set()
            found |= {
                read_routine_name(body)
                for body in statement.content
                if kind_of(body) in {"Subroutine_Body", "Function_Body"}
            }
        elif kind in {
            "Procedure_Declaration_Stmt",
            "External_Stmt",
            "Intrinsic_Stmt",
        }:
            found |= set(list_declared_names(statement))
    return found


def _list_entry_names(routine: Base) -> list[str]:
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
    names: list[str] = []
    for statement in statements:
        if kind_of(statement) == "Entry_Stmt":
            name, _dummies, _suffix = statement.items
            names.append(str(name).lower())
    return names


def _collect_declared_otherwise(node: Base) -> set[str]:
    """
    Collect the lower-case names that a scope declares as neither a variable,
    a type nor a routine of a header.

    They are its namelist groups, its enumerators, and the names of the ENTRY
    statements of the routines written in it.
    """
    found: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Namelist_Stmt":
            found |= {str(group).lower() for group, _objects in statement.items}
        elif kind == "Enum_Def":
            for definition in list_children(statement):
                if kind_of(definition) != "Enumerator_Def_Stmt":
                    continue

                _keyword, listed = definition.items
                enumerators = (
                    list_children(listed)
                    if kind_of(listed) == "Enumerator_List"
                    else [listed]
                )

                # An enumerator with a value is its name, ``=`` and the value.
                found |= {
                    str(
                        find_part(item, "Name")
                        if kind_of(item) == "Enumerator"
                        else item
                    ).lower()
                    for item in enumerators
                }
    for routine in list_written_in(node):
        found |= set(_list_entry_names(routine))
    return found


def _read_scope(node: Base) -> _Scope:
    """
    Read what a module, a routine or a BLOCK construct declares and brings.

    The routines that the scope writes or names are among its variables as
    None, and so are the names that it declares otherwise.
    """
    declared = read_declarations(node)
    elsewhere = _read_elsewhere(node)
    kind = kind_of(node)
    return _Scope(
        {
            **declared,
            **{
                name: _join_elsewhere(declared.get(name), given)
                for name, given in elsewhere.items()
            },
            **dict.fromkeys(
                read_routine_name(item) for item in list_written_in(node)
            ),
            **dict.fromkeys(_collect_routines_named(node)),
            **dict.fromkeys(_collect_declared_otherwise(node)),
        },
        read_imports(node),
        read_derived_types(node),
        read_module_name(node) if kind == "Module" else None,
        frozenset(
            {
                name
                for name, declaration in declared.items()
                if declaration.bounds is not None
            }
            | {
                name
                for name, given in elsewhere.items()
                if any(spec is not None for spec in given.values())
            }
        ),
        frozenset(
            collect_escaping_names(node)
            if kind in {"Subroutine_Subprogram", "Function_Subprogram"}
            else ()
        ),
        {name: declaration.dtype for name, declaration in declared.items()},
        includes_file(node),
    )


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


def list_path_parts(reference: Base) -> Sequence[Base]:
    """
    List the parts of a reference, which ``read_path`` names in their order:
    ``objects(i)`` and ``a`` for ``objects(i)%a``.
    """
    return (
        list_children(reference)
        if kind_of(reference) == "Data_Ref"
        else [reference]
    )


def read_path(reference: Base) -> list[str] | None:
    """
    Read the lower-case names of a variable and of the components that a
    reference selects of it: ``["objects", "a"]`` for ``objects(i)%a``,
    ``["a"]`` for ``a`` and for ``a(i)``.

    Returns None where a part is neither a name nor one with subscripts.
    """
    parts = list_path_parts(reference)
    if any(kind_of(part) not in {"Name", "Part_Ref"} for part in parts):
        return None

    return [
        read_reference_name(part)
        if kind_of(part) == "Part_Ref"
        else str(part).lower()
        for part in parts
    ]


class Names:
    """
    What the scopes of one routine declare, and what reaches them from
    modules.

    A name is looked up from the routine outwards: the routine, then the
    routine or module that contains it, and so on.
    The first of these scopes that declares the name, or brings it by a USE
    statement, decides what it means, and the scopes outside it are not read.
    In::

        module grid
          real :: dx(10)
        contains
          subroutine step()
            use sizes, only: dx
            dx = 1
          end subroutine
        end module

    ``dx`` in ``step`` is the variable of ``sizes``, not the array of ``grid``.
    """

    dummies: set[str]

    def __init__(self, scope: Procedure, modules: Modules):
        self.modules = modules

        # Innermost first: the routine, then its hosts.
        self.scopes = [_read_scope(node) for node in (scope.node, *scope.hosts)]

        self.own = read_declarations(scope.node)
        heading = read_heading(scope.node)

        # The arrays of a main program live as long as the run, like a module's.
        self.program = kind_of(heading) == "Program_Stmt"

        # A main program has no arguments.
        self.dummies = set(list_dummy_names(scope.node))

        self.node = scope.node

        # Whether a SAVE statement may keep any variable of the routine from
        # one call to the next.
        self.saving = any(
            kind_of(statement) == "Save_Stmt"
            for statement in list_children(
                find_part(scope.node, "Specification_Part")
            )
        )

    def find(self, name: str) -> Declaration | None:
        """
        Find the declaration of ``name``; None when the sources do not say.
        """
        found = self.locate(name)
        return None if found is None else found.declaration

    def locate(self, name: str) -> Located | None:
        """
        Find the declaration of ``name`` and the module that declares it.

        Returns None when the sources do not say.
        """
        found = self._find_in_scopes(
            name.lower(), lambda offer: offer.variables
        )
        return None if found is None else Located(found.module, found.value)

    def find_module_variable(self, name: str) -> Entity | None:
        """
        Find the variable of a module that ``name`` means: the module that
        holds it and the name it has there.

        After ``use fields, only: u => velocity``, ``u`` means
        ``Entity("fields", "velocity")``.
        A variable of the module that the routine is written in goes by its
        own name.
        Returns None for a variable of the routine or of a host routine, and
        where the sources do not say.
        """
        name = name.lower()
        if self.find(name) is None:
            return None

        entity = self.find_entity(name)
        if entity is None or entity.module is not None:
            return entity

        # The scope that declares the variable: a module, or a routine.
        declaring = next(
            (
                scope
                for scope in self.scopes
                if name in scope.variables or name in scope.types
            ),
            None,
        )
        if declaring is None or declaring.module is None:
            return None
        return Entity(declaring.module, name)

    def find_name_of(self, variable: Entity) -> str | None:
        """
        Find a name that the routine sees a variable of a module by: the first
        that ``list_names_of`` lists.

        Returns None where the routine sees the variable by no name.
        """
        return next(self.list_names_of(variable), None)

    def list_names_of(self, variable: Entity) -> Iterator[str]:
        """
        List the names that the routine sees a variable of a module by (see
        ``find_module_variable``).

        The variable's own name comes first, then the names that USE statements
        give.
        """
        names = dict.fromkeys(
            [
                variable.name,
                *(
                    local
                    for scope in self.scopes
                    for item in scope.imports
                    for local in item.names
                ),
            ]
        )
        return (
            name
            for name in names
            if self.find_module_variable(name) == variable
        )

    def _find_in_scopes[Offered: (Declaration, DerivedType)](
        self,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
    ) -> Meaning[Offered] | None:
        """
        Find what the routine means by ``name`` in ``table``.

        The innermost scope that declares the name as anything, or brings it by
        a USE statement, decides.
        A routine or a type that a USE statement brings hides a variable of the
        host as much as a variable does; a name that its module keeps private
        hides nothing.
        ``table`` gives the variables or the derived types of a scope.
        Returns None if unknown.
        """
        for scope in self.scopes:
            if name in table(scope):
                found = table(scope)[name]
                return None if found is None else Meaning(None, found)
            if name in scope.variables or name in scope.types:
                return None

            brought = self.modules.find_brought(scope.imports, name, table)
            if (
                brought is not None
                or any(name in item.names for item in scope.imports)
                or self.modules.holds(scope.imports, name)
            ):
                return brought
        return None

    def find_named(self, name: str) -> Named | None:
        """
        Find what the innermost scope that names ``name`` makes it.

        The scope is the routine, a host, or a module that their USE statements
        bring it from.

        A scope names what it declares, shapes or writes, the routines it
        names, its dummy arguments and result, what its USE statements bring,
        and, where it includes a file, any name.
        A USE statement that lists the name decides even where the sources do
        not show what the name is there: then it is no known array.
        Unlike ``locate``, a USE statement of a module that no source holds
        decides for every name it may bring, so a function of that module
        hides an array of an outer scope.
        An intrinsic module is the exception: what it may bring is no variable
        and calls nothing impure (see ``uses.is_intrinsic_module``), so a name
        that it may bring is looked for further out.
        Returns None where no scope names the name.
        """
        for scope in self.scopes:
            found = self._find_named_in(scope, name, None, ())
            if found is not None:
                return found
        return None

    def find_named_in(self, block: Base, name: str) -> Named | None:
        """
        Find what a BLOCK construct makes ``name``, as ``find_named`` finds it
        in a scope of the routine; None where the construct does not name it.
        """
        return self._find_named_in(_read_scope(block), name, None, ())

    def _find_named_in(
        self,
        scope: _Scope,
        name: str,
        module: str | None,
        seen: tuple[str, ...],
    ) -> Named | None:
        """
        Find what ``scope`` makes ``name``: by what it names itself, or else by
        what its USE statements bring (see ``find_named``).

        ``scope`` is the module ``module``, or a scope of the routine where
        None; ``seen`` are the modules asked on the way.
        """
        if (
            name in scope.variables
            or name in scope.types
            or name in scope.arrays
            or name in scope.header_names
        ):
            declared = scope.variables.get(name)
            return Named(
                None if declared is None else Located(module, declared),
                name in scope.arrays,
                scope.type_specs.get(name),
            )

        for brought in list_brought_from(scope.imports, name):
            used, there = brought.module, brought.original_name
            offer = self.modules.read_used(brought)

            # A module that includes a file may bring any name, as one that no
            # source holds.
            shown = offer is not None and not offer.includes
            if shown and used not in seen and self.modules.shows(used, there):
                found = self._find_named_in(offer, there, used, (*seen, used))
                if found is not None:
                    return found

            if (
                brought.listed
                or (
                    offer is None
                    and not is_intrinsic_module(used, brought.nature)
                )
                or (offer is not None and offer.includes)
            ):
                return Named(None, is_array=False)

        # An included file may name it.
        return Named(None, is_array=False) if scope.includes else None

    def find_entity(self, name: str) -> Entity | None:
        """
        Find the ``Entity`` that ``name`` stands for, as ``locate`` finds it.

        Two names of one variable find the same (see ``Modules.find_origin``).
        Returns None where the sources do not show what the name is.
        """
        name = name.lower()
        for scope in self.scopes:
            if name in scope.variables or name in scope.types:
                return Entity(None, name)

            found = self.modules.find_origin(scope.imports, name)
            if found is not None:
                return found
            if any(name in item.names for item in scope.imports):
                return None
        return None

    def locate_reference(self, reference: Base) -> Located | None:
        """
        Locate what a reference to a component selects, ``objects(i)%a`` as
        much as ``object%a``, as ``locate_component`` does.

        Returns None where the reference selects no data component the types
        show: a routine bound to a type, or a part that is neither a name nor
        one with subscripts.
        """
        path = read_path(reference)
        return None if path is None else self.locate_component(path)

    def find_component(self, path: Sequence[str]) -> Declaration | None:
        """
        Find the declaration of what a path of names selects, that of ``coef``
        for ``("last", "coef")`` (see ``locate_component``).

        Returns None when the sources do not say.
        """
        found = self.locate_component(path)
        return None if found is None else found.declaration

    def locate_component(self, path: Sequence[str]) -> Located | None:
        """
        Locate what a path of names selects, as ``locate`` does.

        The path selects a variable, ``("a",)`` for ``a``, or a component of
        one, ``("object", "a")`` for ``object%a``. A component is declared where
        its type, or a type that it extends, is defined.
        """
        return self._locate_components(self.locate(path[0]), path[1:])

    def find_component_of(
        self, found: Named, components: Sequence[str]
    ) -> Named | None:
        """
        Find what a path of components selects of what ``found`` names: ``x``
        for what names ``one`` and ``["x"]`` in ``one%x``.

        The components are those of the type that the name's declaration gives,
        as the scope that declares it sees the type (see ``locate_component``).
        No components select what ``found`` names itself.
        Returns None where the types do not show the component.
        """
        if not components:
            return found

        located = self._locate_components(found.located, components)
        if located is None:
            return None

        declared = located.declaration
        return Named(located, declared.bounds is not None, declared.dtype)

    def may_be_pointer(self, found: Named, components: Sequence[str]) -> bool:
        """
        Tell whether what a path of components selects of what ``found`` names
        may be a pointer.

        It may where its declaration has the POINTER attribute, or where none
        tells what it is.
        A parent component is part of the object, never a pointer.
        """
        if components and self._is_parent_component(found, components):
            return False

        located = self._locate_components(found.located, components)
        return located is None or "pointer" in located.declaration.attributes

    def may_hold_pointer(self, found: Named, components: Sequence[str]) -> bool:
        """
        Tell whether what a path of components selects of what ``found`` names
        may hold a pointer.

        It may where it is no variable of an intrinsic type: an object of a
        derived type may have pointers among its components, and of a variable
        without a type declaration nothing is told.
        The path is that of ``find_component_of``.
        """
        selected = self.find_component_of(found, components)
        return (
            selected is None
            or selected.type_spec is None
            or not _INTRINSIC_TYPE.match(normalize(selected.type_spec))
        )

    def _is_parent_component(
        self, found: Named, components: Sequence[str]
    ) -> bool:
        """
        Tell whether a path of components ends in a parent component.

        ``base`` is one in ``one%base``, for ``one`` of a type that extends
        ``base``: the part of the object that the parent type declares.
        No declaration of a component gives it.
        The path is that of ``find_component_of``.
        """
        located = self._locate_components(found.located, components[:-1])
        type_name = None if located is None else _read_type_name(located)
        defined = (
            self._find_derived_type(located.module, type_name)
            if located is not None and type_name is not None
            else None
        )
        return defined is not None and defined.value.parent == components[-1]

    def _locate_components(
        self, found: Located | None, components: Sequence[str]
    ) -> Located | None:
        """
        Locate what a path of components selects of the variable that
        ``found`` locates, as ``locate_component`` does.
        """
        for name in components:
            if found is None:
                return None

            found = self._locate_type_component(
                found.module, _read_type_name(found), name
            )
        return found

    def _locate_type_component(
        self, module: str | None, type_name: str | None, name: str
    ) -> Located | None:
        """
        Locate the component ``name`` of a derived type, as ``locate`` does.

        The type is ``type_name`` as ``module`` sees it or, where ``module`` is
        None, as the routine sees it.
        A component that the type does not define is looked for in the type it
        extends.
        """
        seen: set[tuple[str | None, str]] = set()
        while type_name is not None and (module, type_name) not in seen:
            seen.add((module, type_name))
            defined = self._find_derived_type(module, type_name)
            if defined is None:
                return None

            module, derived = defined.module, defined.value
            if name in derived.components:
                return Located(module, derived.components[name])

            type_name = derived.parent
        return None

    def _find_derived_type(
        self, module: str | None, name: str
    ) -> Meaning[DerivedType] | None:
        """
        Find the derived type ``name`` and the module that defines it.

        The type is looked for as ``module``, which declares what is of the
        type, sees it or, where ``module`` is None, as the routine and its hosts
        see it.
        """
        if module is not None:
            return self.modules.find_within(
                module, name, lambda offer: offer.types
            )

        return self._find_in_scopes(name, lambda offer: offer.types)

    def is_array(self, name: str) -> bool:
        """
        Tell whether ``name`` is an array that its type declaration shapes, or
        a DIMENSION statement alone.

        A name that another statement shapes, such as ``w`` after
        ``target :: w(8)``, is none here: nothing is told of it (see
        ``_Scope``).
        ``find_named`` tells it for an array.
        """
        found = self.find(name)
        return found is not None and found.bounds is not None

    def is_call(self, node: Base) -> bool:
        """
        Tell whether a node is a reference with subscripts that calls a
        function: ``f(x)`` or ``f(x)%a``, where ``f`` is no array that the
        sources declare.

        ``real :: f`` may declare the type of an external function, so ``f(x)``
        is a call then too.
        A part after ``%``, as ``f(x)`` of ``o%f(x)``, is none: what it selects
        is a component (see ``locate_reference``).
        """
        return (
            kind_of(node) == "Part_Ref"
            and (
                kind_of(node.parent) != "Data_Ref"
                or list_children(node.parent)[0] is node
            )
            and not self.is_array(read_reference_name(node))
        )

    def read_rank(self, name: str) -> int:
        """
        Read the rank of ``name``, 0 for a scalar.

        Raises ``Unchanged`` when the sources do not say, and for an array that
        is a pointer or has no declared extent.
        """
        name = name.lower()
        found = self.find(name)
        if found is None:
            raise Unchanged(
                f"{name} is not declared in the project's sources with all its attributes"
            )

        if found.bounds is None:
            return 0

        if "pointer" in found.attributes:
            raise Unchanged(
                f"{name} is a pointer and may share storage with another array"
            )

        if "*" in found.bounds:
            raise Unchanged(f"{name} has no declared extent")
        return len(find_top_level_parts(found.bounds, ","))

    def is_allocatable(self, name: str) -> bool:
        return "allocatable" in self.find(name).attributes

    def _find_one_call_variable(self, name: str) -> Declaration | None:
        """
        Find the declaration of a variable of the procedure's own that lives
        for one call.

        Returns None for any other name, and for one that a statement besides
        its type declaration shapes or stores (see ``_Scope``).
        """
        found = self.scopes[0].variables.get(name)
        lasting = (
            found is None
            or name in self.dummies
            or self.keeps_value(found)
            or _LASTING.search(found.attributes)
        )
        return None if lasting else found

    def keeps_value(self, declared: Declaration) -> bool:
        """
        Tell whether a variable of the routine's own keeps its value from one
        call to the next.

        It does in a main program, by SAVE, or by an initial value.
        """
        return (
            self.program
            or self.saving
            or declared.initialized
            or "save" in declared.attributes
        )

    def is_private(self, name: str) -> bool:
        """
        Check whether ``name`` is an array of the procedure's own, with no life
        beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        return self._find_one_call_variable(name.lower()) is not None

    def find_reach(self, name: str) -> Reach:
        """
        Find what besides the routine's own statements may change the
        lower-case ``name`` while the routine runs (see ``Reach``).
        """
        found = self.find_named(name)
        declared = (
            found.located.declaration
            if found is not None and found.located is not None
            else None
        )

        # A variable that a statement besides its type declaration stores, in
        # COMMON, by EQUIVALENCE or as a TARGET or a POINTER, has none here.
        if declared is None or _POINTED.search(declared.attributes):
            return Reach.ANYTHING
        if "parameter" in declared.attributes:
            return Reach.NOTHING

        # A saved variable keeps its value from one call to the next.
        saved = name not in self.dummies and self.keeps_value(declared)
        if name in self.own and not saved and name not in self._named_inside:
            return Reach.NOTHING
        return Reach.CALLS

    @cached_property
    def _named_inside(self) -> set[str]:
        """
        The names that the routine's internal routines name without declaring
        them: those of the routine, or of its hosts, that they may change.
        """
        found: set[str] = set()
        for inner in list_written_in(self.node):
            own = {*read_declarations(inner), *collect_escaping_names(inner)}
            found |= set(list_names_in(inner)) - own
        return found

    def is_own_scalar(self, name: str) -> bool:
        """
        Check whether the lower-case ``name`` is a scalar of the procedure's
        own, with no life beyond one call.
        """
        found = self._find_one_call_variable(name)
        return found is not None and found.bounds is None
