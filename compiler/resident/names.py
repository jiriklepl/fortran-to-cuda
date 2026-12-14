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

    They are the names in its statements of the kinds in ``ELSEWHERE``.
    """
    return {
        str(name).lower()
        for statement in list_children(find_part(node, "Specification_Part"))
        if kind_of(statement) in ELSEWHERE
        for name in walk(statement)
        if kind_of(name) == "Name"
    }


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

    # What each module that was looked for offers.
    # None for one that no source of the project holds.
    read: dict[str, _Scope | None]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read = own, others, {}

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
        Read what ``module`` offers, the first time it is looked for.

        Returns None for a module that no source of the project holds.
        """
        if module not in self.read:
            node = self.find_module(module)
            self.read[module] = None if node is None else _read_scope(node)
        return self.read[module]

    def find_offered[Offered: (Declaration, DerivedType)](
        self,
        module: str,
        name: str,
        table: Callable[[_Scope], Mapping[str, Offered | None]],
        seen: tuple[str, ...] = (),
    ) -> tuple[str, Offered] | None:
        """
        Find what ``module`` offers as ``name`` in ``table``.

        It is the module's own or what the module passes on, and comes with
        the name of the module that holds it. ``table`` gives the variables or
        the derived types of a module; ``seen`` are the modules that were
        asked on the way. Returns None if unknown.
        """
        offer = self._read_module(module)
        if offer is None or module in seen:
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


def _read_scope(node: Base) -> _Scope:
    """Read what a module or a procedure declares and what it brings."""
    return _Scope(
        {
            **read_declarations(node),
            **dict.fromkeys(_collect_shaped_elsewhere(node)),
            **dict.fromkeys(
                str(read_heading(item).items[1]).lower()
                for item in list_written_in(node)
            ),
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

        It is what the innermost scope that declares the name says, or what
        that scope's USE statements bring: a name that the procedure's USE
        statement brings hides the one its host declares. ``table`` gives the
        variables or the derived types of a scope. Returns None if unknown.
        """
        for scope in self.scopes:
            if name in table(scope):
                found = table(scope)[name]
                return None if found is None else (None, found)

            brought = self.modules.find_brought(scope.imports, name, table)
            if brought is not None or any(
                name in item.names for item in scope.imports
            ):
                return brought
        return None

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

        The type is looked for as ``module`` offers it or, where ``module`` is
        None, as the procedure and its hosts see it. The module that defines
        it is None for a type of the procedure or of its hosts.
        """
        if module is not None:
            return self.modules.find_offered(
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
