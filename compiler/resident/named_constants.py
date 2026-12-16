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

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_part,
    kind_of,
    list_children,
    parse_fortran,
    read_module_name,
)
from compiler.frontend.uses import may_mean_source
from compiler.resident.editing import INTEGER_LITERAL
from compiler.resident.names import (
    ELSEWHERE,
    MODULE_LINE,
    Access,
    Import,
    includes_file,
    list_brought_from,
    read_access,
    read_imports,
)
from compiler.resident.procedures import (
    Procedure,
    collect_escaping_names,
    find_entity_bounds,
    find_entity_initializer,
    list_names_in,
    list_type_declarations,
    read_entity_name,
)

# The value of each name that a scope declares or brings: that of an integer
# named constant whose value is an integer literal, else None.
_Values = dict[str, int | None]

# The statements other than type declarations that declare names.
# One that gives a name an attribute, such as SAVE, declares a variable of a
# name that nothing else declares.
_DECLARING = frozenset(
    {
        "Parameter_Stmt",
        "Enum_Def",
        "Asynchronous_Stmt",
        "Bind_Stmt",
        "Namelist_Stmt",
        "Protected_Stmt",
        "Save_Stmt",
        "Volatile_Stmt",
        *ELSEWHERE,
    }
)


def _list_initialized_names(statement: Base) -> Iterator[str]:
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
            # An element or a component begins with the name of its variable.
            yield list_names_in(item)[0]


def _list_names_outside_type_declarations(node: Base) -> Iterator[str]:
    """
    List the lower-case names that a module or a routine declares otherwise than
    by a type declaration.

    They are a routine's dummy arguments and result, the variables that DATA
    statements give values, and the names in the statements of ``_DECLARING``.
    Such a statement may also name what it only reads, such as ``n`` in
    ``dimension a(n)``: that name then has no known value in the scope, which
    costs a fold and never gives a wrong value.
    """
    if kind_of(node) != "Module":
        yield from collect_escaping_names(node)

    for statement in list_children(find_part(node, "Specification_Part")):
        # The parser holds PARAMETER statements among the IMPLICIT ones.
        for item in (
            list_children(statement)
            if kind_of(statement) == "Implicit_Part"
            else (statement,)
        ):
            if kind_of(item) == "Data_Stmt":
                yield from _list_initialized_names(item)
            elif kind_of(item) in _DECLARING:
                yield from list_names_in(item)


def _read_declared(node: Base) -> _Values:
    """
    Read the names that a module or a routine declares itself, each with its
    value.

    For ``integer, parameter :: west = 1, east = west + 1``: ``west`` is 1 and
    ``east`` None, as is each name that is no integer named constant, such as a
    variable or a dummy argument.
    """
    values: _Values = dict.fromkeys(_list_names_outside_type_declarations(node))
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


def _merge_value(values: _Values, name: str, value: int | None) -> None:
    """
    Give ``name`` its value in ``values``, or None where it has another value
    there already.
    """
    values[name] = value if values.get(name, value) == value else None


class _Module(NamedTuple):
    """
    What a module declares and brings by USE statements, and which of these
    names other scopes may use.
    """

    declared: _Values
    imports: list[Import]
    access: Access

    # Whether it includes a file (see ``names.includes_file``).
    includes: bool


class _BroughtValues(NamedTuple):
    """
    The names that USE statements bring, each with its value, and whether they
    may bring any other name.
    """

    values: _Values

    # Whether a USE statement without ONLY uses a module whose names no source
    # shows, itself or through modules that pass their names on.
    unknown: bool


# What a USE statement of a module that no source holds brings.
_UNKNOWN = _BroughtValues({}, True)


def _read_module_values(node: Base) -> _Module:
    """Read what a module declares, brings and lets other scopes use."""
    return _Module(
        _read_declared(node),
        read_imports(node),
        read_access(node),
        includes_file(node),
    )


class IntegerConstants:
    """
    The integer named constants of a project's modules, each read where it is
    declared.
    """

    def __init__(self, modules: Mapping[str, Sequence[_Module]]):
        # What each module declares and brings, by its lower-case name: more
        # than once where several sources hold a module of that name.
        self._modules = modules

        # What a USE statement of each module brings, once it was asked for.
        self._offered: dict[str, _BroughtValues] = {}

    def find_values(self, routine: Procedure) -> dict[str, int]:
        """
        Find the value of each integer named constant that a routine sees, by
        lower-case name.

        A name comes from the innermost scope that has it: the routine, the
        routine that it is written in, or its module. A scope has the names that
        it declares and those that its USE statements bring. A name whose value
        is not known stands for no constant, and hides the name of an outer
        scope all the same: a variable, a constant whose value is no literal, a
        name that two USE statements bring with different values, one that a
        module which no source holds may bring, or one that an included file may
        declare.
        """
        values: _Values = {}
        for node in (*reversed(routine.hosts), routine.node):
            brought = self._find_values_brought(read_imports(node))
            if brought.unknown or includes_file(node):
                values = {}
            values |= brought.values | _read_declared(node)
        return {
            name: value for name, value in values.items() if value is not None
        }

    def _find_values_brought(self, imports: Sequence[Import]) -> _BroughtValues:
        """
        Find the names that the USE statements of one scope bring, each with its
        value.

        A name comes from the modules that ``names.list_brought_from`` lists. A
        name that two statements bring with different values has none.
        """
        # A USE statement that says INTRINSIC reads no module of the sources:
        # its module may bring any name.
        offers = {
            (statement.module, statement.nature): (
                self._find_values_offered(statement.module)
                if may_mean_source(statement.nature)
                else _UNKNOWN
            )
            for statement in imports
        }

        # The names that a statement lists, and those that its module offers.
        named = {
            name
            for statement in imports
            for name in (
                *statement.names,
                *(
                    ()
                    if statement.only
                    else offers[statement.module, statement.nature].values
                ),
            )
        }

        brought: _Values = {}
        for name in sorted(named):
            for found in list_brought_from(imports, name):
                values = offers[found.module, found.nature].values
                if found.listed or found.original_name in values:
                    _merge_value(brought, name, values.get(found.original_name))
        return _BroughtValues(
            brought,
            any(
                not statement.only
                and offers[statement.module, statement.nature].unknown
                for statement in imports
            ),
        )

    def _find_values_offered(self, module: str) -> _BroughtValues:
        """
        Find the names that a USE statement of ``module`` may bring: those that
        the module lets other scopes use, each with its value.
        """
        if module not in self._modules or any(
            found.includes for found in self._modules[module]
        ):
            return _UNKNOWN

        if module not in self._offered:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._offered[module] = _BroughtValues({}, False)

            offered: _Values = {}
            unknown = False
            for found in self._modules[module]:
                brought = self._find_values_brought(found.imports)

                # A name that only a PUBLIC or PRIVATE statement lists is no
                # constant of the module.
                names = (
                    dict.fromkeys(found.access.named)
                    | brought.values
                    | found.declared
                )
                for name, value in names.items():
                    if found.access.shows(name):
                        _merge_value(offered, name, value)

                # A module that is PRIVATE by default passes on only the names
                # that it lists.
                if brought.unknown and found.access.public:
                    unknown = True
            self._offered[module] = _BroughtValues(offered, unknown)
        return self._offered[module]


# The constants of sources that hold no modules: a routine sees only those of
# its own scopes.
NO_CONSTANTS = IntegerConstants({})


def collect_integer_constants(texts: Iterable[str]) -> IntegerConstants:
    """
    Collect the integer named constants of the modules in ``texts``, and what
    the modules bring from each other by USE statements.
    """
    modules: dict[str, list[_Module]] = {}
    for text in texts:
        if not MODULE_LINE.search(text):
            continue

        for node in parse_fortran(text).content:
            if kind_of(node) == "Module":
                modules.setdefault(read_module_name(node), []).append(
                    _read_module_values(node)
                )
    return IntegerConstants(modules)
