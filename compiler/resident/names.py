"""What the names in a procedure stand for: its own declarations, its hosts', and those of the modules it uses.

The passes that rewrite statements ask whether a name is a scalar or an array,
of which rank, and with which attributes. ``Names`` answers for one procedure
from the project's sources; ``Unchanged`` says why something cannot be told,
and with it why a statement stays as it is.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of, required_part
from compiler.resident.editing import top_level_parts
from compiler.resident.procedures import Declaration, Procedure, declarations_of, dummy_names, heading_of

# Intrinsic functions whose result for arrays is the function of each element.
ELEMENTAL = frozenset({
    "abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "min", "max", "mod", "modulo", "sign", "real", "dble", "int", "nint", "floor", "ceiling", "aint", "anint", "dim",
    "merge", "conjg", "aimag", "cmplx", "btest", "iand", "ior", "ieor", "not", "ishft", "ibset", "ibclr", "ibits"})
# Statements that give a name a shape or storage outside its type declaration.
ELSEWHERE = frozenset({"Dimension_Stmt", "Allocatable_Stmt", "Pointer_Stmt", "Target_Stmt", "Common_Stmt",
                        "Equivalence_Stmt"})
# The line that opens a module, with the module's name.
_MODULE_LINE = re.compile(r"(?im)^[ \t]*module[ \t]+(\w+)[ \t]*(?:!.*)?$")
# What makes a variable more than storage of one call of its procedure.
_LASTING = re.compile(r"\b(allocatable|pointer|target|save)\b")


class _Import(NamedTuple):
    """A USE statement: its module, whether it has ONLY, and the names it brings, each with its name there."""

    module: str
    only: bool
    names: dict[str, str]


class _Module(NamedTuple):
    """What a module offers: its declarations, its USE statements, and the names given a shape or storage elsewhere."""

    declarations: dict[str, Declaration]
    imports: list[_Import]
    elsewhere: set[str]


class Unchanged(Exception):
    """Why a statement stays as it is."""


def subscripts_of(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return list(listed.items) if kind_of(listed) == "Section_Subscript_List" else [listed]


def _shaped_elsewhere(node: Base) -> set[str]:
    """The lower-case names that statements of a scope give a shape or storage outside a type declaration."""
    specification = part_of(node, "Specification_Part")
    return {str(name).lower() for statement in (specification.content if specification is not None else ())
            if kind_of(statement) in ELSEWHERE for name in walk(statement) if kind_of(name) == "Name"}


def imports_of(node: Base) -> list[_Import]:
    """The USE statements of a scope."""
    found: list[_Import] = []
    specification = part_of(node, "Specification_Part")
    for statement in (specification.content if specification is not None else ()):
        if kind_of(statement) != "Use_Stmt":
            continue
        _nature, _colons, module, only, listed = statement.items
        names: dict[str, str] = {}
        for item in (listed.items if listed is not None else ()):
            # Operators and assignments are no names of variables.
            local, there = ((str(item.items[1]), str(item.items[2])) if kind_of(item) == "Rename"
                            else (str(item), str(item)))
            if re.fullmatch(r"\w+", local) and re.fullmatch(r"\w+", there):
                names[local.lower()] = there.lower()
        found.append(_Import(str(module).lower(), "ONLY" in str(only or "").upper(), names))
    return found


class Modules:
    """What the modules of a project declare, read from their sources when a name is looked for."""

    read: dict[str, _Module | None]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read = own, others, {}

    @cached_property
    def _opened(self) -> dict[str, list[str]]:
        """The texts that open a module of each lower-case name: this source alone where it does, else the others."""
        opened: dict[str, list[str]] = {}
        mine = {name.lower() for name in _MODULE_LINE.findall(self.own)}
        for name in mine:
            opened[name] = [self.own]
        for text in self.others:
            for name in dict.fromkeys(name.lower() for name in _MODULE_LINE.findall(text)):
                if name not in mine:
                    opened.setdefault(name, []).append(text)
        return opened

    def _module(self, module: str) -> _Module | None:
        if module not in self.read:
            self.read[module] = None
            for text in self._opened.get(module, ()):
                # The whole source: the tree of a text that the passes read is parsed once.
                node = next((item for item in parse_fortran(text).content if kind_of(item) == "Module"
                             and str(required_part(item, "Module_Stmt").items[1]).lower() == module), None)
                if node is None:
                    continue
                self.read[module] = _Module(declarations_of(node), imports_of(node), _shaped_elsewhere(node))
                break
        return self.read[module]

    def find(self, module: str, name: str, seen: tuple[str, ...] = ()) -> Declaration | None:
        """The declaration of ``name`` as ``module`` offers it, its own or one it passes on; None if unknown."""
        entry = self._module(module)
        if entry is None or module in seen:
            return None
        declarations, imports, elsewhere = entry
        if name in elsewhere:
            return None
        if name in declarations:
            return declarations[name]
        return self.through(imports, name, (*seen, module))

    def through(self, imports: Iterable[_Import], name: str, seen: tuple[str, ...] = ()) -> Declaration | None:
        for module, only, names in imports:
            if name in names:
                found = self.find(module, names[name], seen)
            elif only or name in names.values():
                continue  # Not on the list, or renamed away.
            else:
                found = self.find(module, name, seen)
            if found is not None:
                return found
        return None


class Names:
    """What the scopes of one procedure declare, and what reaches them from modules."""

    declared: dict[str, Declaration]
    elsewhere: set[str]
    dummies: set[str]

    def __init__(self, scope: Procedure, modules: Modules):
        self.declared, self.elsewhere = {}, set()
        self.modules = modules
        # Innermost first: the procedure's own USE statements, then its hosts'.
        self.imports = [item for node in (scope.node, *scope.hosts) for item in imports_of(node)]
        self.own = declarations_of(scope.node)
        heading = heading_of(scope.node)
        # The arrays of a main program live as long as the run, like a module's.
        self.program = kind_of(heading) == "Program_Stmt"
        # A main program has no arguments.
        self.dummies = set(dummy_names(scope.node))
        for node in (*reversed(scope.hosts), scope.node):
            self.declared.update(declarations_of(node))
            self.elsewhere |= _shaped_elsewhere(node)

    def find(self, name: str) -> Declaration | None:
        """The declaration of ``name``, or None when the sources do not say."""
        name = name.lower()
        if name in self.elsewhere:
            return None
        if name in self.declared:
            return self.declared[name]
        return self.modules.through(self.imports, name)

    def array(self, name: str) -> bool:
        found = self.find(name)
        return found is not None and found.bounds is not None

    def rank(self, name: str) -> int:
        """The rank of ``name``, 0 for a scalar; raises when the sources do not say."""
        name = name.lower()
        found = self.find(name)
        if found is None:
            raise Unchanged(f"{name} is not declared in the project's sources with all its attributes")
        if found.bounds is None:
            return 0
        if "pointer" in found.attributes:
            raise Unchanged(f"{name} is a pointer and may share storage with another array")
        if "*" in found.bounds:
            raise Unchanged(f"{name} has no declared extent")
        return len(top_level_parts(found.bounds, ","))

    def allocatable(self, name: str) -> bool:
        return "allocatable" in self.find(name).attributes

    def _of_one_call(self, name: str) -> Declaration | None:
        """The declaration of a variable of the procedure's own with no life beyond one call, or None."""
        found = self.own.get(name)
        lasting = found is None or name in self.dummies or self.program or _LASTING.search(found.attributes) \
            or found.initialized
        return None if lasting else found

    def private(self, name: str) -> bool:
        """Whether ``name`` is an array of the procedure's own, with no life beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        return self._of_one_call(name.lower()) is not None

    def own_scalar(self, name: str) -> bool:
        """Whether the lower-case ``name`` is a scalar of the procedure's own, with no life beyond one call."""
        found = self._of_one_call(name)
        return found is not None and found.bounds is None
