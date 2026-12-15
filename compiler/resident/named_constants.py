"""
The integer named constants of a project's sources, and the value that a name
has in one routine.

Two modules may each declare a constant of one name, with a value of its own.
A name in a routine means what the routine sees: its own declaration, else that
of the routine it is written in, else its module's, and in each of these
scopes also what a USE statement brings. With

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

import re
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
from compiler.resident.editing import INTEGER_LITERAL
from compiler.resident.names import ELSEWHERE, MODULE_LINE, Import, read_imports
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
        "Data_Stmt",
        "Namelist_Stmt",
        "Protected_Stmt",
        "Save_Stmt",
        "Volatile_Stmt",
        *ELSEWHERE,
    }
)

# The names of the IEEE modules, which all begin with ``ieee_``.
_IEEE_NAMES = re.compile(r"ieee_\w+")

# The names that a USE statement of an intrinsic module may bring: those that
# the Fortran 2023 standard gives the module, and those that gfortran adds,
# such as ``c_int128_t``.
_INTRINSIC_NAMES = {
    "iso_c_binding": re.compile(r"c_\w+|f_c_string"),
    "iso_fortran_env": re.compile(
        r"""(?x)
        (u?int|real|logical)\d+
        | (character|integer|logical|real)_kinds
        | atomic_(int|logical)_kind
        | (character|file|numeric)_storage_size
        | (error|input|output)_unit
        | (iostat|stat)_\w+
        | (current|initial|parent)_team
        | (event|lock|notify|team)_type
        | compiler_(options|version)
        """
    ),
    "ieee_arithmetic": _IEEE_NAMES,
    "ieee_exceptions": _IEEE_NAMES,
    "ieee_features": _IEEE_NAMES,
}

# The names that any other module that no source holds may bring.
_ANY_NAME = re.compile(r"\w+")


def _list_names_outside_type_declarations(node: Base) -> Iterator[str]:
    """
    List the lower-case names that a module or a routine declares otherwise
    than by a type declaration.

    They are a routine's dummy arguments and result, and the names in the
    statements of ``_DECLARING``. Such a statement may also name what it only
    reads, such as ``n`` in ``dimension a(n)``: that name then has no known
    value in the scope, which costs a fold and never gives a wrong value.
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
            if kind_of(item) in _DECLARING:
                yield from list_names_in(item)


def _read_declared(node: Base) -> _Values:
    """
    Read the names that a module or a routine declares itself, each with its
    value.

    For ``integer, parameter :: west = 1, east = west + 1``: ``west`` is 1 and
    ``east`` None, as is each name that is no integer named constant, such as
    a variable or a dummy argument.
    """
    values: _Values = dict.fromkeys(_list_names_outside_type_declarations(node))
    for declaration in list_type_declarations(node):
        attributes = [item.lower() for item in declaration.attributes]
        constant = (
            declaration.dtype.lower().startswith("integer")
            and "parameter" in attributes
        )

        # An array, by a DIMENSION attribute or by bounds of its own, has no
        # one value.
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

    # Whether a name that no PUBLIC or PRIVATE statement or attribute lists is
    # public.
    public: bool

    # Whether each name that a PUBLIC or PRIVATE statement or attribute lists
    # is public.
    listed: dict[str, bool]


class _Brought(NamedTuple):
    """
    The names that USE statements bring, each with its value, and the modules
    that may bring names besides.
    """

    values: _Values

    # The modules that no source holds and that a USE statement without ONLY
    # uses, itself or through modules that pass their names on.
    unread: frozenset[str]

    def may_bring(self, name: str) -> bool:
        """Tell whether a module of ``unread`` may bring ``name``."""
        return any(
            _INTRINSIC_NAMES.get(module, _ANY_NAME).fullmatch(name)
            for module in self.unread
        )


def _read_module(node: Base) -> _Module:
    """Read what a module declares, brings and lets other scopes use."""
    public = True
    listed: dict[str, bool] = {}
    for statement in list_children(find_part(node, "Specification_Part")):
        if kind_of(statement) == "Access_Stmt":
            access, names = statement.items
            if names is None:
                public = str(access).upper() == "PUBLIC"
            for name in list_names_in(names):
                listed[name] = str(access).upper() == "PUBLIC"

    for declaration in list_type_declarations(node):
        attributes = {item.lower() for item in declaration.attributes}
        if attributes & {"public", "private"}:
            listed.update(
                (read_entity_name(entity), "public" in attributes)
                for entity in declaration.entities
            )

    return _Module(_read_declared(node), read_imports(node), public, listed)


class IntegerConstants:
    """
    The integer named constants of a project's modules, each read where it is
    declared.

    ``find_values`` gives the value that a name has in one routine.
    """

    def __init__(self, modules: Mapping[str, Sequence[_Module]]):
        # What each module declares and brings, by its lower-case name: more
        # than once where several sources hold a module of that name.
        self._modules = modules

        # What a USE statement of each module brings, once it was asked for.
        self._offered: dict[str, _Brought] = {}

    def find_values(self, scope: Procedure) -> dict[str, int]:
        """
        Find the value of each integer named constant that a routine sees, by
        lower-case name.

        A name comes from the innermost scope that has it: the routine, the
        routine that it is written in, or its module. A scope has the names that
        it declares and those that its USE statements bring. A name whose value
        is not known stands for no constant, and hides the name of an outer
        scope all the same: a variable, a constant whose value is no literal,
        a name that two USE statements bring with different values, or one that
        a module which no source holds may bring.

        Through a USE statement without ONLY, such a module may bring any name,
        and an intrinsic one those of ``_INTRINSIC_NAMES``.
        """
        values: _Values = {}
        for node in (*reversed(scope.hosts), scope.node):
            brought = self._find_brought(read_imports(node))
            values = {
                name: value
                for name, value in values.items()
                if not brought.may_bring(name)
            }
            values |= brought.values | _read_declared(node)
        return {
            name: value for name, value in values.items() if value is not None
        }

    def _find_brought(self, imports: Sequence[Import]) -> _Brought:
        """
        Find the names that the USE statements of one scope bring, each with
        its value.

        A statement without ONLY brings every name that the module offers. A
        name that two statements bring with different values has none.
        """
        # A name that a rename gives another name comes by that name alone,
        # whichever USE statement of its module has the rename.
        renamed = {
            (module, there)
            for module, _only, names in imports
            for local, there in names.items()
            if local != there
        }

        brought: _Values = {}
        unread: set[str] = set()
        for module, only, names in imports:
            offered = self._find_offered(module)
            given = (
                {}
                if only
                else {
                    name: value
                    for name, value in offered.values.items()
                    if (module, name) not in renamed
                }
            )
            given |= {
                local: offered.values.get(there)
                for local, there in names.items()
            }
            for name, value in given.items():
                _merge_value(brought, name, value)
            if not only:
                unread |= offered.unread
        return _Brought(brought, frozenset(unread))

    def _find_offered(self, module: str) -> _Brought:
        """
        Find the names that a USE statement of ``module`` may bring: those
        that the module lets other scopes use, each with its value.
        """
        # What a module that no source holds brings is not known.
        if module not in self._modules:
            return _Brought({}, frozenset({module}))

        if module not in self._offered:
            # A cycle of USE statements, which no valid source has, brings
            # nothing.
            self._offered[module] = _Brought({}, frozenset())

            offered: _Values = {}
            unread: set[str] = set()
            for found in self._modules[module]:
                brought = self._find_brought(found.imports)

                # A name that only a PUBLIC or PRIVATE statement lists is a
                # variable of the module.
                names = dict.fromkeys(found.listed) | brought.values
                for name, value in (names | found.declared).items():
                    if found.listed.get(name, found.public):
                        _merge_value(offered, name, value)

                # A module that is PRIVATE by default passes on only the names
                # that it lists.
                if found.public:
                    unread |= brought.unread
            self._offered[module] = _Brought(offered, frozenset(unread))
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
                    _read_module(node)
                )
    return IntegerConstants(modules)
