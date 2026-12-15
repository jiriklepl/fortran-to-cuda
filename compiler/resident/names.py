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
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_children,
    parse_fortran,
    require_part,
)
from compiler.resident.editing import find_top_level_parts
from compiler.resident.procedures import (
    Declaration,
    Procedure,
    list_dummy_names,
    list_written_in,
    normalize,
    read_declarations,
    read_entity_name,
    read_heading,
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

# The line that opens a module, with the module's name.
MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")

# What makes a variable more than storage of one call of its procedure.
_LASTING = re.compile(r"\b(allocatable|pointer|target|save)\b")

# The type of an object of a derived type, as a normalized declaration writes
# it, with the name of the type.
_DERIVED = re.compile(r"(?:type|class)\((\w+)\)")

# Where a name is declared: in a module, by its name, or in the procedure or its
# hosts (None), and its declaration.
Located = tuple[str | None, Declaration]


class Import(NamedTuple):
    """
    A USE statement: its module, whether it has ONLY, and the names it brings,
    each with its name there.

    For ``use fields, only: u => velocity, p``: ``fields``, True and
    ``{"u": "velocity", "p": "p"}``.
    """

    module: str
    only: bool
    names: dict[str, str]


class DerivedType(NamedTuple):
    """
    What a derived type declares of its components, and the lower-case name of
    the type it extends, if any.
    """

    components: dict[str, Declaration]
    parent: str | None


class _Scope(NamedTuple):
    """
    What a module or a procedure declares, a module what it offers: its
    variables (None for a name given a shape or storage outside a type
    declaration, of which nothing is told, and for a procedure written in it),
    its USE statements and its derived types.
    """

    variables: dict[str, Declaration | None]
    imports: list[Import]
    types: dict[str, DerivedType]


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
    Read what a module's PUBLIC and PRIVATE statements say, and the PUBLIC and
    PRIVATE attributes of what it declares.
    """
    public = True
    named: dict[str, bool] = {}
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Access_Stmt":
            says = str(statement.items[0]).upper() == "PUBLIC"
            if statement.items[1] is None:
                public = says
            else:
                named |= {
                    str(item).lower(): says
                    for item in walk(statement.items[1])
                    if kind_of(item) == "Name"
                }
            continue

        if kind == "Type_Declaration_Stmt":
            attributes = statement.items[1]
            declared = [
                read_entity_name(item) for item in statement.items[2].items
            ]
        elif kind == "Procedure_Declaration_Stmt":
            attributes = statement.items[1]
            declared = _read_procedures_declared(statement)
        elif kind == "Derived_Type_Def":
            heading = require_part(statement, "Derived_Type_Stmt")
            attributes = heading.items[0]
            declared = [str(heading.items[1]).lower()]
        else:
            continue
        for item in list_children(attributes):
            if kind_of(item) == "Access_Spec":
                says = str(item).upper() == "PUBLIC"
                named |= dict.fromkeys(declared, says)
    return Access(public, named)


class Unchanged(Exception):
    """Why a statement stays as it is."""


def list_subscripts(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return (
        list(listed.items)
        if kind_of(listed) == "Section_Subscript_List"
        else [listed]
    )


def _collect_shaped_elsewhere(node: Base) -> set[str]:
    """
    Collect the lower-case names that a scope shapes outside a type declaration.

    They are the names in its statements of the kinds in ``ELSEWHERE``, but for
    the names of COMMON blocks, which name no variable.
    """
    found: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind not in ELSEWHERE:
            continue

        # A COMMON statement holds each block as a pair of its name and its
        # objects, in a list that ``walk`` does not enter.
        parts = (
            [objects for _block, objects in statement.items[0]]
            if kind == "Common_Stmt"
            else [statement]
        )
        found |= {
            str(name).lower()
            for part in parts
            for name in walk(part)
            if kind_of(name) == "Name"
        }
    return found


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

        _nature, _colons, module, only, listed = statement.items
        names: dict[str, str] = {}
        for item in listed.items if listed is not None else ():
            # Operators and assignments are no names of variables.
            local, there = (
                (str(item.items[1]), str(item.items[2]))
                if kind_of(item) == "Rename"
                else (str(item), str(item))
            )
            if re.fullmatch(r"\w+", local) and re.fullmatch(r"\w+", there):
                names[local.lower()] = there.lower()

        found.append(
            Import(
                str(module).lower(), "ONLY" in str(only or "").upper(), names
            )
        )
    return found


class Modules:
    """
    What the modules of a project declare, read from their sources when a name
    is looked for.
    """

    # What each module that was looked for declares and brings, None for one
    # that no source of the project holds, and what each one held lets the
    # scopes that use it see.
    read: dict[str, _Scope | None]
    access: dict[str, Access]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read, self.access = own, others, {}, {}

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
                    and str(require_part(item, "Module_Stmt").items[1]).lower()
                    == module
                ):
                    return item
        return None

    def _read_module(self, module: str) -> _Scope | None:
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

    def shows(self, module: str, name: str) -> bool:
        """
        Tell whether ``module``, one that the sources hold, lets the scopes that
        use it see ``name``.
        """
        if self._read_module(module) is None:
            return False
        return self.access[module].shows(name)

    def holds(
        self, imports: Iterable[Import], name: str, seen: tuple[str, ...] = ()
    ) -> bool:
        """
        Tell whether USE statements bring ``name`` from a module that the
        sources hold, as anything: a variable, a derived type or a procedure.
        """
        for module, there in list_brought_from(imports, name):
            offer = self._read_module(module)
            if offer is None or module in seen or not self.shows(module, there):
                continue
            if (
                there in offer.variables
                or there in offer.types
                or self.holds(offer.imports, there, (*seen, module))
            ):
                return True
        return False

    def find_origin(
        self, imports: Iterable[Import], name: str, seen: tuple[str, ...] = ()
    ) -> tuple[str, str] | None:
        """
        Find what USE statements bring as ``name``: the module of the sources
        that declares it, and the name it has there.

        Two names that USE statements bring for one variable of a module, as
        ``use sizes, only: p => nx`` beside ``nx``, find the same. Returns None
        where they bring nothing that the sources show.
        """
        for module, there in list_brought_from(imports, name):
            offer = self._read_module(module)
            if offer is None or module in seen or not self.shows(module, there):
                continue
            if there in offer.variables or there in offer.types:
                return module, there
            found = self.find_origin(offer.imports, there, (*seen, module))
            if found is not None:
                return found
        return None

    def find_offered[Offered: (Declaration, DerivedType)](
        self,
        module: str,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> tuple[str, Offered] | None:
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
    ) -> tuple[str, Offered] | None:
        """
        Find what ``module`` itself means by ``name`` in ``table``, public or
        not: what it declares, or what its USE statements bring.

        It comes with the name of the module that holds it. ``table`` gives the
        variables or the derived types of a module; ``seen`` are the modules
        that were asked on the way. Returns None if unknown.
        """
        offer = self._read_module(module)
        if offer is None:
            return None

        if name in table(offer):
            found = table(offer)[name]
            return None if found is None else (module, found)
        return self.find_brought(offer.imports, name, table, (*seen, module))

    def find_brought[Offered: (Declaration, DerivedType)](
        self,
        imports: Iterable[Import],
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> tuple[str, Offered] | None:
        """
        Find what ``name`` is in the modules that USE statements bring it from.

        ``imports`` are the USE statements; the other arguments and the result
        are those of ``find_offered``.
        """
        for module, there in list_brought_from(imports, name):
            found = self.find_offered(module, there, table, seen)
            if found is not None:
                return found
        return None


def _collect_procedures_named(node: Base) -> set[str]:
    """
    Collect the lower-case names that a scope gives procedures it does not
    write: the generic names and the bodies of its interface blocks, and what
    its PROCEDURE and EXTERNAL statements declare.
    """
    found: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Interface_Block":
            # An operator's interface names no procedure.
            generic = require_part(statement, "Interface_Stmt").items[0]
            if kind_of(generic) == "Name":
                found.add(str(generic).lower())
            # A comment may come before the heading of a body.
            found |= {
                str(read_heading(body).items[1]).lower()
                for body in statement.content
                if kind_of(body) in {"Subroutine_Body", "Function_Body"}
            }
        elif kind == "Procedure_Declaration_Stmt":
            found |= set(_read_procedures_declared(statement))
        elif kind == "External_Stmt":
            found |= {str(item).lower() for item in statement.items[1].items}
    return found


def _read_procedures_declared(statement: Base) -> list[str]:
    """
    Read the lower-case names that a PROCEDURE statement declares: ``hook``
    for ``procedure(shape), pointer :: hook => null()``.
    """
    return [
        str(item if kind_of(item) == "Name" else item.items[0]).lower()
        for item in statement.items[2].items
    ]


def _read_scope(node: Base) -> _Scope:
    """
    Read what a module or a procedure declares and what it brings.

    The procedures that the scope writes, or names without writing them, are
    among its variables as None: names that hold no variable.
    """
    return _Scope(
        {
            **read_declarations(node),
            **dict.fromkeys(_collect_shaped_elsewhere(node)),
            **dict.fromkeys(
                str(read_heading(item).items[1]).lower()
                for item in list_written_in(node)
            ),
            **dict.fromkeys(_collect_procedures_named(node)),
        },
        read_imports(node),
        read_derived_types(node),
    )


def list_brought_from(
    imports: Iterable[Import], name: str
) -> Iterator[tuple[str, str]]:
    """
    List the modules that USE statements may bring a name from, each with the
    name there.

    After ``use grid`` and ``use fields, only: u => velocity``, the name ``u``
    may come from ``("grid", "u")`` and ``("fields", "velocity")``.
    """
    for module, only, names in imports:
        if name in names:
            yield module, names[name]
        elif not only and name not in names.values():
            # Not on the list, or renamed away.
            yield module, name


def read_path(reference: Base) -> list[str] | None:
    """
    Read the lower-case names of the parts of a reference to a component,
    ``["objects", "a"]`` for ``objects(i)%a``.

    Returns None where a part is neither a name nor one with subscripts.
    """
    parts = reference.items
    if any(kind_of(part) not in {"Name", "Part_Ref"} for part in parts):
        return None
    return [
        str(part.items[0] if kind_of(part) == "Part_Ref" else part).lower()
        for part in parts
    ]


class Names:
    """
    What the scopes of one procedure declare, and what reaches them from
    modules.

    A name means what the innermost scope that declares it, or that brings it
    by a USE statement, says of it: the procedure, else its host, and so on.
    """

    dummies: set[str]

    def __init__(self, scope: Procedure, modules: Modules):
        self.modules = modules

        # Innermost first: the procedure, then its hosts.
        self.scopes = [_read_scope(node) for node in (scope.node, *scope.hosts)]

        self.own = read_declarations(scope.node)
        heading = read_heading(scope.node)

        # The arrays of a main program live as long as the run, like a module's.
        self.program = kind_of(heading) == "Program_Stmt"

        # A main program has no arguments.
        self.dummies = set(list_dummy_names(scope.node))

    def find(self, name: str) -> Declaration | None:
        """
        Find the declaration of ``name``; None when the sources do not say.
        """
        found = self.locate(name)
        return None if found is None else found[1]

    def locate(self, name: str) -> Located | None:
        """
        Find the declaration of ``name`` and the module that declares it.

        The module is None for a name of the procedure or of its hosts. Returns
        None when the sources do not say.
        """
        return self._find_in_scopes(name.lower(), lambda offer: offer.variables)

    def _find_in_scopes[Offered: (Declaration, DerivedType)](
        self,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
    ) -> tuple[str | None, Offered] | None:
        """
        Find what the procedure means by ``name`` in ``table``, with the module
        that holds it: None for a scope of the procedure's own.

        It is what the innermost scope that declares the name, as anything,
        says, or what that scope's USE statements bring: a name that the
        procedure's USE statement brings hides the one its host declares, a
        procedure or a type as much as a variable, and a name that the module
        keeps private hides nothing. ``table`` gives the variables or the
        derived types of a scope. Returns None if unknown.
        """
        for scope in self.scopes:
            if name in table(scope):
                found = table(scope)[name]
                return None if found is None else (None, found)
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

    def find_entity(self, name: str) -> tuple[str | None, str] | None:
        """
        Find what ``name`` stands for, as ``locate`` finds it: the module that
        declares it and the name it has there, or None and ``name`` for what
        the procedure or a host declares.

        Two names of one variable find the same (see ``Modules.find_origin``).
        Returns None where the sources do not show what the name is.
        """
        name = name.lower()
        for scope in self.scopes:
            if name in scope.variables or name in scope.types:
                return None, name

            found = self.modules.find_origin(scope.imports, name)
            if found is not None:
                return found
            if any(
                name in item.names for item in scope.imports
            ) or self.modules.holds(scope.imports, name):
                return None
        return None

    def locate_reference(self, reference: Base) -> Located | None:
        """
        Locate what a reference to a component selects, ``objects(i)%a`` as
        much as ``object%a``, as ``locate_component`` does.

        Returns None where the reference selects no data component the types
        show: a procedure bound to a type, or a part that is neither a name nor
        one with subscripts.
        """
        path = read_path(reference)
        return None if path is None else self.locate_component(path)

    def locate_component(self, path: Sequence[str]) -> Located | None:
        """
        Locate what a path of names selects, as ``locate`` does.

        The path selects a variable, ``("a",)`` for ``a``, or a component of
        one, ``("object", "a")`` for ``object%a``. A component is declared where
        its type, or a type that it extends, is defined.
        """
        found = self.locate(path[0])
        for name in path[1:]:
            typed = (
                _DERIVED.fullmatch(normalize(found[1].dtype))
                if found is not None
                else None
            )
            found = (
                self._locate_type_component(found[0], typed[1], name)
                if found is not None and typed is not None
                else None
            )
        return found

    def _locate_type_component(
        self, module: str | None, type_name: str | None, name: str
    ) -> Located | None:
        """
        Locate the component ``name`` of a derived type, as ``locate`` does.

        The type is ``type_name`` as ``module`` offers it or, where ``module``
        is None, as the procedure sees it. A component that the type does not
        define is looked for in the type it extends.
        """
        seen: set[tuple[str | None, str]] = set()
        while type_name is not None and (module, type_name) not in seen:
            seen.add((module, type_name))
            defined = self._find_derived_type(module, type_name)
            if defined is None:
                return None

            module, derived = defined
            if name in derived.components:
                return module, derived.components[name]

            type_name = derived.parent
        return None

    def _find_derived_type(
        self, module: str | None, name: str
    ) -> tuple[str | None, DerivedType] | None:
        """
        Find the derived type ``name`` and the module that defines it.

        The type is looked for as ``module``, which declares what is of the
        type, sees it or, where ``module`` is None, as the procedure and its
        hosts see it. The module that defines it is None for a type of the
        procedure or of its hosts.
        """
        if module is not None:
            return self.modules.find_within(
                module, name, lambda offer: offer.types
            )
        return self._find_in_scopes(name, lambda offer: offer.types)

    def is_array(self, name: str) -> bool:
        found = self.find(name)
        return found is not None and found.bounds is not None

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

        Returns None for any other name.
        """
        found = self.own.get(name)
        lasting = (
            found is None
            or name in self.dummies
            or self.program
            or _LASTING.search(found.attributes)
            or found.initialized
        )
        return None if lasting else found

    def is_private(self, name: str) -> bool:
        """
        Check whether ``name`` is an array of the procedure's own, with no life
        beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        return self._find_one_call_variable(name.lower()) is not None

    def is_own_scalar(self, name: str) -> bool:
        """
        Check whether the lower-case ``name`` is a scalar of the procedure's
        own, with no life beyond one call.
        """
        found = self._find_one_call_variable(name)
        return found is not None and found.bounds is None
