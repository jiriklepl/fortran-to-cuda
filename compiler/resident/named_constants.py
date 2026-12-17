"""
The integer named constants of a project's sources, and the value that a name
has in one routine.

Two modules may each declare a constant of one name, with a value of its own.

For example, with

    module kinds
      integer, parameter :: wall = 1, inlet = 4
    end module

    module faces
      use kinds, only: inlet
      integer, parameter :: wall = 2
    contains
      subroutine apply(u)
      ...

the names of ``faces::apply`` have the values ``{"inlet": 4, "wall": 2}``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

from fparser.two.utils import Base

from compiler.frontend.resolver import Declared, Resolver
from compiler.resident.editing import INTEGER_LITERAL
from compiler.resident.procedures import (
    Procedure,
    find_entity_bounds,
    find_entity_initializer,
    list_type_declarations,
    read_entity_name,
)

# The value of each name that a scope declares by a type declaration: that of
# an integer named constant whose value is an integer literal, else None.
_Values = dict[str, int | None]


def _read_values(node: Base) -> _Values:
    """
    Read the value of each name that a module or a routine declares by a type
    declaration.

    For ``integer, parameter :: west = 1, east = west + 1``: ``west`` is 1 and
    ``east`` None, as is each name that is no integer named constant, such as a
    variable.
    """
    values: _Values = {}
    for declaration in list_type_declarations(node):
        attributes = [item.lower() for item in declaration.attributes]
        constant = (
            declaration.dtype.lower().startswith("integer")
            and "parameter" in attributes
        )

        # An array, by a DIMENSION attribute or by bounds of its own, has no one
        # value.
        shaped = any(item.startswith("dimension") for item in attributes)
        for entity in declaration.entities:
            initializer = find_entity_initializer(entity)
            value = (
                "" if initializer is None else str(initializer).replace(" ", "")
            )
            scalar = not shaped and find_entity_bounds(entity) is None
            values[read_entity_name(entity)] = (
                int(value)
                if constant and scalar and INTEGER_LITERAL.match(value)
                else None
            )
    return values


class IntegerConstants:
    """
    The integer named constants of a project's modules, each read where it is
    declared.
    """

    def __init__(self, resolver: Resolver):
        self.resolver = resolver

        # The values that each module declares, by its name.
        self._values: dict[str, _Values] = {}

    def find_values(self, routine: Procedure) -> Mapping[str, int]:
        """
        Find the value of each integer named constant that a routine sees, by
        lower-case name.

        A name means what the resolver says (see
        ``resolver.Resolver.find_meaning``), and has the value of its integer
        named constant there.
        A name whose value is not known stands for no constant, and hides the
        name of an outer scope all the same: a variable, a constant whose value
        is no literal, a name that two USE statements bring from two entities,
        one that a module which no source holds may bring, or one that an
        included file may declare.
        """
        return _SeenValues(self, routine)

    def read_module_values(self, module: str) -> _Values:
        """
        Read the value of each name that ``module`` declares by a type
        declaration (see ``_read_values``).
        """
        if module not in self._values:
            node = self.resolver.find_module(module)
            self._values[module] = {} if node is None else _read_values(node)
        return self._values[module]

    def list_seen(self, routine: Procedure) -> Iterator[str]:
        """
        List the names that a routine may see a constant by: those that its
        scopes name, and those that their USE statements may bring.
        """
        for node in (routine.node, *routine.hosts):
            table = self.resolver.read_table(node)
            yield from table.named
            for statement in table.imports:
                yield from statement.names
                if not statement.only:
                    yield from self.resolver.list_offered(statement.module)


class _SeenValues(Mapping[str, int]):
    """
    The values of the integer named constants that a routine sees, each found
    when it is asked for.
    """

    def __init__(self, constants: IntegerConstants, routine: Procedure):
        self._constants, self._routine = constants, routine
        self._chain = (routine.node, *routine.hosts)

        # The values of the names asked for, and those that each scope of the
        # routine declares, by the ``id`` of its node.
        self._found: dict[str, int | None] = {}
        self._declared: dict[int, _Values] = {}

    def __getitem__(self, name: str) -> int:
        if name not in self._found:
            self._found[name] = self._find_value(name)

        value = self._found[name]
        if value is None:
            raise KeyError(name)
        return value

    def _find_value(self, name: str) -> int | None:
        """
        Find the value of the integer named constant that the lower-case
        ``name`` means; None where it means none, or one whose value is no
        integer literal.
        """
        found = self._constants.resolver.find_meaning(self._chain, name)
        if not isinstance(found, Declared):
            return None
        if found.node is None:
            return self._constants.read_module_values(found.module or "").get(
                found.name
            )

        key = id(found.node)
        if key not in self._declared:
            self._declared[key] = _read_values(found.node)
        return self._declared[key].get(found.name)

    def __iter__(self) -> Iterator[str]:
        return (
            name
            for name in dict.fromkeys(self._constants.list_seen(self._routine))
            if name in self
        )

    def __len__(self) -> int:
        return sum(1 for _name in self)


# The constants of sources that hold no modules: a routine sees only those of
# its own scopes.
NO_CONSTANTS = IntegerConstants(Resolver(lambda module: None))


def collect_integer_constants(texts: Iterable[str]) -> IntegerConstants:
    """
    Collect the integer named constants of the modules in ``texts``, and what
    the modules bring from each other by USE statements.
    """
    return IntegerConstants(Resolver.read(list(texts)))
