"""What the names in a procedure stand for: its own declarations, its hosts', and those of the modules it uses.

The passes that rewrite statements ask whether a name is a scalar or an array,
of which rank, and with which attributes. ``Names`` answers for one procedure
from the project's sources; ``Unchanged`` says why something cannot be told,
and with it why a statement stays as it is.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of, required_part
from compiler.resident.procedures import Declaration, Procedure, declarations_of, heading_of

# Intrinsic functions whose result for arrays is the function of each element.
ELEMENTAL = frozenset({
    "abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "min", "max", "mod", "modulo", "sign", "real", "dble", "int", "nint", "floor", "ceiling", "aint", "anint", "dim",
    "merge", "conjg", "aimag", "cmplx", "btest", "iand", "ior", "ieor", "not", "ishft", "ibset", "ibclr", "ibits"})
# Statements that give a name a shape or storage outside its type declaration.
ELSEWHERE = frozenset({"Dimension_Stmt", "Allocatable_Stmt", "Pointer_Stmt", "Target_Stmt", "Common_Stmt",
                        "Equivalence_Stmt"})
# A USE statement: the module, whether it has ONLY, and {local name: name there}.
_Import = tuple[str, bool, dict[str, str]]
# What a module offers: its declarations, its USE statements, and the names that get a shape or storage elsewhere.
_Module = tuple[dict[str, Declaration], list[_Import], set[str]]

class Unchanged(Exception):
    """Why a statement stays as it is."""


def subscripts_of(reference: Base) -> list[Base]:
    listed = reference.items[1]
    return list(listed.items) if kind_of(listed) == "Section_Subscript_List" else [listed]


def imports_of(node: Base) -> list[_Import]:
    """The USE statements of a scope: ``(module, only, {local name: name there})`` each."""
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
        found.append((str(module).lower(), "ONLY" in str(only or "").upper(), names))
    return found


class Modules:
    """What the modules of a project declare, read from their sources when a name is looked for."""

    read: dict[str, _Module | None]

    def __init__(self, own: str, others: Sequence[str]):
        # The other sources are read only when a name leads out of this one.
        self.own, self.others, self.read = own, others, {}

    def _module(self, module: str) -> _Module | None:
        if module not in self.read:
            self.read[module] = None
            pattern = re.compile(rf"(?im)^[ \t]*module[ \t]+{re.escape(module)}[ \t]*(?:!.*)?$")
            for text in (self.own, *(() if pattern.search(self.own) else self.others)):
                if pattern.search(text) is None:
                    continue
                # The whole source: the tree of a text that the passes read is parsed once.
                node = next((item for item in walk(parse_fortran(text)) if kind_of(item) == "Module"
                             and str(required_part(item, "Module_Stmt").items[1]).lower() == module), None)
                if node is None:
                    continue
                specification = part_of(node, "Specification_Part")
                elsewhere = {str(name).lower() for statement in (specification.content if specification else ())
                             if kind_of(statement) in ELSEWHERE for name in walk(statement) if kind_of(name) == "Name"}
                self.read[module] = (declarations_of(node), imports_of(node), elsewhere)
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
        self.dummies = {str(item).lower() for item in getattr(heading.items[2], "items", ())} \
            if kind_of(heading) != "Program_Stmt" else set()
        for node in (*reversed(scope.hosts), scope.node):
            self.declared.update(declarations_of(node))
            specification = part_of(node, "Specification_Part")
            for statement in (specification.content if specification is not None else ()):
                if kind_of(statement) in ELSEWHERE:
                    self.elsewhere |= {str(name).lower() for name in walk(statement) if kind_of(name) == "Name"}

    def find(self, name: str) -> Declaration | None:
        """``(type, attributes, bounds, initialized)`` of ``name``, or None when the sources do not say."""
        name = name.lower()
        if name in self.elsewhere:
            return None
        if name in self.declared:
            return self.declared[name]
        return self.modules.through(self.imports, name)

    def array(self, name: str) -> bool:
        found = self.find(name)
        return found is not None and found[2] is not None

    def rank(self, name: str) -> int:
        """The rank of ``name``, 0 for a scalar; raises when the sources do not say."""
        name = name.lower()
        found = self.find(name)
        if found is None:
            raise Unchanged(f"{name} is not declared in the project's sources with all its attributes")
        _dtype, attributes, bounds, _initialized = found
        if bounds is None:
            return 0
        if "pointer" in attributes:
            raise Unchanged(f"{name} is a pointer and may share storage with another array")
        if "*" in bounds:
            raise Unchanged(f"{name} has no declared extent")
        depth, rank = 0, 1
        for character in bounds:
            depth += (character == "(") - (character == ")")
            rank += character == "," and depth == 0
        return rank

    def allocatable(self, name: str) -> bool:
        return "allocatable" in self.find(name)[1]

    def private(self, name: str) -> bool:
        """Whether ``name`` is an array of the procedure's own, with no life beyond one call.

        Such an array is working storage of the host statements around it; a
        nest that assigns it could not become an entry while they read it.
        """
        found = self.own.get(name.lower())
        return (found is not None and name.lower() not in self.dummies and not self.program
                and not re.search(r"\b(allocatable|pointer|target|save)\b", found[1]) and not found[3])
