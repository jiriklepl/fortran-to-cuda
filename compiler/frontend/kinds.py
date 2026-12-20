"""
The INTEGER constants of a scope and the kinds they select, under the supported
ABI model.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import find_sole_actual
from compiler.frontend.resolver import Resolver
from compiler.frontend.syntax import (
    find_dimension,
    find_entity_initializer,
    get_intrinsic_type_spec,
    kind_of,
    list_children,
)
from compiler.frontend.uses import read_use_statement
from compiler.ir import (
    Binary,
    CompilationError,
    ScalarType,
    SourceLocation,
    Unary,
)
from compiler.ir.integers import (
    INTEGER_MAX,
    evaluate_integer,
    fits_integer,
    make_integer,
)
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND, REAL_OF_KIND

# The kind constants that the intrinsic modules export, by module.
INTRINSIC_KINDS = {
    "iso_fortran_env": {"int32": 4, "int64": 8, "real32": 4, "real64": 8},
    "iso_c_binding": {"c_float": 4, "c_double": 8},
}

# INTEGER decimal ranges of the GNU Fortran LP64 toolchain, smallest first.
_INTEGER_RANGES = {1: 2, 2: 4, 4: 9, 8: 18, 16: 38}

# These additional names only select kinds for INTEGER literals.
# No new scalar type is needed because the literal converts to REAL.
_LITERAL_KINDS = {
    "iso_fortran_env": {
        **INTRINSIC_KINDS["iso_fortran_env"],
        "int8": 1,
        "int16": 2,
        "atomic_int_kind": 4,
        "atomic_logical_kind": 4,
        "real128": 16,
    },
    "iso_c_binding": {
        **INTRINSIC_KINDS["iso_c_binding"],
        "c_signed_char": 1,
        "c_short": 2,
        "c_int": 4,
        "c_long": 8,
        "c_long_long": 8,
        "c_intmax_t": 8,
        "c_intptr_t": 8,
        "c_ptrdiff_t": 8,
        "c_size_t": 8,
        "c_bool": 1,
        "c_char": 1,
        "c_long_double": 10,
        "c_float128": 16,
        "c_float_complex": 4,
        "c_double_complex": 8,
        "c_long_double_complex": 10,
        "c_float128_complex": 16,
        **{
            f"c_int{suffix}{kind * 8}_t": kind
            for suffix in ("", "_least")
            for kind in _INTEGER_RANGES
        },
        "c_int_fast8_t": 1,
        "c_int_fast16_t": 8,
        "c_int_fast32_t": 8,
        "c_int_fast64_t": 8,
        "c_int_fast128_t": 16,
    },
}

# The scalar types of INTEGER and LOGICAL declarations, by type and kind: those
# of the default kind.
_SCALAR_TYPES = {
    ("integer", DEFAULT_KIND): ScalarType.INTEGER,
    ("logical", DEFAULT_KIND): ScalarType.LOGICAL,
}

# The names of the types of numbers and truth values, as the bindings of the
# sources have them.
PLAIN_TYPES = frozenset({"real", "integer", "logical"})

# The types an entry takes as arrays and scalar values, each with its kind: REAL
# of either kind and default INTEGER.
NUMERIC_TYPES = frozenset(
    {("real", DEFAULT_KIND), ("real", DOUBLE_KIND), ("integer", DEFAULT_KIND)}
)

# The syntax of literal constants of numbers and truth values.
_LITERALS = frozenset(
    {
        "Real_Literal_Constant",
        "Int_Literal_Constant",
        "Logical_Literal_Constant",
    }
)

# What a kind or other INTEGER constant expression can be given as: its syntax,
# a name or a value.
KindValue = Base | str | int

# Two modules can declare different named constants with the same name.
type _Active = frozenset[tuple[KindScope, str]]


class ModuleKinds(NamedTuple):
    """Where direct lowering looks for a module's imported named constants."""

    node: Base
    resolver: Resolver
    scopes: Mapping[str, KindScope]


class IntrinsicKind(NamedTuple):
    """
    A kind constant of an intrinsic module: the module, the name it exports and
    the kind.
    """

    module: str
    name: str
    kind: int


def is_double_literal(text: str) -> bool:
    """
    Tell whether a REAL literal constant without a kind is of double precision.

    It is when its exponent letter is D, as in ``1.0d0``.
    """
    return "d" in text.lower()


def read_intrinsic_kind_imports(node: Base) -> dict[str, IntrinsicKind]:
    """
    Read the kind constants that a USE statement takes from an intrinsic module.

    Each comes by the name the scope has for it, as the constant that the
    module exports: ``use iso_fortran_env, only: wp => real64`` gives
    ``{"wp": IntrinsicKind("iso_fortran_env", "real64", 8)}``.

    Empty for any other statement, for a module that exports no kind constant
    and for a module that the statement says is ``non_intrinsic``. ``node`` is
    a statement of the original source, unchanged.
    """
    return dict(_list_kind_imports(node, INTRINSIC_KINDS))


def _list_kind_imports(
    node: Base, table: Mapping[str, Mapping[str, int]]
) -> Iterator[tuple[str, IntrinsicKind]]:
    """Keep distinct imports under one name so callers can reject ambiguity."""
    if kind_of(node) != "Use_Stmt":
        return

    use = read_use_statement(node)
    available = table.get(use.module, {})
    if not available or use.nature == "non_intrinsic":
        return

    if not use.only:
        renamed = {item.remote for item in use.items if item.renamed}
        for name, value in available.items():
            if name not in renamed:
                yield name, IntrinsicKind(use.module, name, value)

    for item in use.items:
        if item.remote in available:
            yield (
                item.local,
                IntrinsicKind(use.module, item.remote, available[item.remote]),
            )


class KindScope:
    """
    The INTEGER constants of a scope under the supported ABI model, each
    evaluated when it is asked for.

    ``parent`` is the ``KindScope`` of the scope around: it gives the names
    that this one neither imports nor declares.

    Unsupported, unrelated module declarations must not make a selected routine
    fail. In particular, an arbitrary variable named ``knd`` is never assumed to
    mean double precision.
    """

    def __init__(
        self,
        specification: Base | None = None,
        parent: KindScope | None = None,
        *,
        module: ModuleKinds | None = None,
        integer_literal: bool = False,
    ):
        self.parent = parent
        self._module = module
        self._specification = specification
        self._integer_literal = integer_literal
        self._read_selectors = module is not None or integer_literal
        imports: dict[str, IntrinsicKind] = {}

        # A non-default INTEGER can select a kind without becoming a default
        # INTEGER operand in lower_name.
        self._selectors: dict[str, Base] = {}
        scalars: set[str] = set()

        # The names a specification imports or declares, each with its value or
        # expression if it is a default INTEGER constant, else None.
        self.values: dict[str, KindValue | None] = {}
        for node in getattr(specification, "content", ()):
            if kind_of(node) == "Use_Stmt" and integer_literal:
                for name, item in _list_kind_imports(node, _LITERAL_KINDS):
                    if imports.setdefault(name, item) != item:
                        self.values[name] = None
                    elif name not in self.values:
                        self.values[name] = item.kind
            elif kind_of(node) == "Use_Stmt":
                self.values.update(
                    (name, item.kind)
                    for name, item in read_intrinsic_kind_imports(node).items()
                )
            elif kind_of(node) == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                parameter = any(
                    str(item).upper() == "PARAMETER"
                    for item in getattr(attributes, "items", ())
                )
                base, selector = (
                    dtype.items
                    if kind_of(dtype) == "Intrinsic_Type_Spec"
                    else (None, None)
                )
                default_integer = base == "INTEGER" and selector is None
                scalar_integer = (
                    self._read_selectors
                    and base == "INTEGER"
                    and find_dimension(attributes) is None
                )

                for entity in entities.items:
                    written, dimensions, length, _ = entity.items
                    name = str(written).lower()
                    self.values[name] = None
                    if dimensions is not None or length is not None:
                        continue

                    if scalar_integer:
                        scalars.add(name)
                    if integer_literal and not scalar_integer:
                        continue
                    if parameter and (default_integer or scalar_integer):
                        initializer = find_entity_initializer(entity)
                        if default_integer:
                            self.values[name] = initializer
                        elif initializer is not None:
                            self._selectors[name] = initializer
            elif module is not None and kind_of(node) == "Implicit_Part":
                for statement in list_children(node):
                    if kind_of(statement) == "Parameter_Stmt":
                        self._read_constants(statement, scalars)

    def _read_constants(self, statement: Base, scalars: set[str]) -> None:
        """Read a PARAMETER statement for declared INTEGER scalars."""
        _, definitions = statement.items
        for definition in list_children(definitions):
            name, value = definition.items
            if str(name).lower() in scalars:
                self._selectors[str(name).lower()] = value

    def has_constant(self, name: str) -> bool:
        if name in self.values:
            return self.values[name] is not None
        return self.parent is not None and self.parent.has_constant(name)

    def evaluate_constant(
        self,
        node: KindValue,
        location: SourceLocation,
        active: _Active = frozenset(),
    ) -> int:
        """
        Evaluate an INTEGER constant expression, such as ``2 * wp`` or
        ``kind(1.0d0)``.

        ``node`` is its syntax, the name of a constant or the value itself.
        ``active`` tracks each name in its defining scope to catch cycles.
        Unsupported expressions raise ``CompilationError`` at ``location``.
        """
        kind = kind_of(node)
        if isinstance(node, int):
            return node
        if kind == "Name" or isinstance(node, str):
            return self._evaluate_named(str(node).lower(), location, active)
        if kind == "Int_Literal_Constant":
            digits, selector = node.items
            if selector is None:
                return int(digits)
            if self._integer_literal:
                self._require_integer_kind(selector, location, active)
                return int(digits)
        if kind == "Parenthesis":
            return self.evaluate_constant(node.items[1], location, active)
        if kind == "Intrinsic_Function_Reference":
            value = self._evaluate_intrinsic_kind(node, location, active)
            if value is not None:
                return value
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            operand = make_integer(
                self.evaluate_constant(items[1], location, active)
            )
            value = evaluate_integer(Unary(str(items[0]), operand), location)
            if value is not None:
                return value
        if self._read_selectors and kind == "Mult_Operand":
            left, operator, right = node.items
            if operator == "**":
                base = self.evaluate_constant(left, location, active)
                exponent = self.evaluate_constant(right, location, active)

                # Larger powers of |base| >= 2 overflow default INTEGER.
                if (
                    fits_integer(base)
                    and 0 <= exponent <= INTEGER_MAX.bit_length()
                ):
                    value = base**exponent
                    if fits_integer(value):
                        return value

        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/"}:
            left = make_integer(
                self.evaluate_constant(items[0], location, active)
            )
            right = make_integer(
                self.evaluate_constant(items[2], location, active)
            )
            value = evaluate_integer(
                Binary(str(items[1]), left, right), location
            )
            if value is not None:
                return value
        raise CompilationError(
            f"unsupported INTEGER kind constant {node}", location
        )

    def _evaluate_named(
        self, name: str, location: SourceLocation, active: _Active
    ) -> int:
        """
        Evaluate a name: digits, or a constant of this scope or of one around
        it.
        """
        if name.isdigit():
            return int(name)

        if (self, name) in active:
            raise CompilationError(f"cyclic kind parameter {name}", location)

        if name in self.values:
            value = self._selectors.get(name, self.values[name])
            if value is not None:
                return self.evaluate_constant(
                    value, location, active | {(self, name)}
                )
        elif self.parent is not None:
            return self.parent.evaluate_constant(name, location, active)
        elif self._module is not None:
            module = self._module
            declared = module.resolver.find_declared((module.node,), name)
            if declared is not None and declared.module is not None:
                owner = module.scopes[declared.module]
                if self._integer_literal:
                    owner = owner._get_literal_scope
                return owner.evaluate_constant(declared.name, location, active)
        raise CompilationError(
            f"unresolved INTEGER kind parameter {name}", location
        )

    def _evaluate_intrinsic_kind(
        self, node: Base, location: SourceLocation, active: _Active
    ) -> int | None:
        """
        Evaluate KIND of a literal, SELECTED_INT_KIND or SELECTED_REAL_KIND.

        Returns None for any other intrinsic reference.
        """
        name, arguments = node.items
        if self._integer_literal and str(name).upper() == "SELECTED_INT_KIND":
            argument = find_sole_actual(arguments, "r")
            if argument is None:
                return None
            requested = self.evaluate_constant(argument, location, active)
            for kind, maximum in _INTEGER_RANGES.items():
                if requested <= maximum:
                    return kind
            return -1

        if self._read_selectors and str(name).upper() == "SELECTED_REAL_KIND":
            argument = find_sole_actual(arguments, "p")
            if argument is not None:
                precision = self.evaluate_constant(argument, location, active)
                if precision <= 6:
                    return DEFAULT_KIND
                if precision <= 15:
                    return DOUBLE_KIND
            return None

        argument = find_sole_actual(arguments, "x")
        if (
            argument is None
            or str(name).upper() != "KIND"
            or kind_of(argument) not in _LITERALS
        ):
            return None

        value, selector = argument.items
        if selector is not None:
            return self.evaluate_constant(selector, location, active)
        return (
            DOUBLE_KIND
            if kind_of(argument) == "Real_Literal_Constant"
            and is_double_literal(value)
            else DEFAULT_KIND
        )

    @cached_property
    def _get_literal_scope(self) -> KindScope:
        """Keep extra INTEGER literal selectors local to this conversion."""
        return KindScope(
            self._specification,
            self.parent._get_literal_scope if self.parent else None,
            module=self._module,
            integer_literal=True,
        )

    def check_integer_literal_kind(
        self, selector: KindValue, location: SourceLocation
    ) -> None:
        """Require an INTEGER literal kind available in GNU Fortran."""
        scope = self._get_literal_scope
        scope._require_integer_kind(selector, location, frozenset())

    def _require_integer_kind(
        self, selector: KindValue, location: SourceLocation, active: _Active
    ) -> None:
        value = self.evaluate_constant(selector, location, active)
        if value not in _INTEGER_RANGES:
            raise CompilationError(
                f"unsupported INTEGER kind {value}", location
            )

    def resolve_real_type(
        self, selector: KindValue, location: SourceLocation
    ) -> ScalarType:
        """
        Resolve a kind selector to the REAL type of that kind.

        For ``8``, or a constant whose value is 8, it is ``ScalarType.REAL``. A
        kind other than 4 and 8 raises ``CompilationError`` at ``location``.
        """
        value = self.evaluate_constant(selector, location)
        if value not in REAL_OF_KIND:
            raise CompilationError(
                f"unsupported REAL kind {value}; supported kinds are 4 and 8",
                location,
            )
        return REAL_OF_KIND[value]


def convert_intrinsic_type_spec(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> ScalarType | None:
    """
    Convert an ``Intrinsic_Type_Spec`` into the scalar type it declares.

    ``real(8)`` and ``double precision`` give ``ScalarType.REAL``. Returns None
    where lowering has no scalar type for it, as for ``complex`` and
    ``integer(8)``.

    The kind selector is evaluated by ``kinds``; one that cannot be evaluated,
    or a REAL kind that is not a supported one, raises ``CompilationError`` at
    ``location``. INTEGER and LOGICAL are supported in the default kind, with
    or without a selector that says so.
    """
    dtype, kind = get_intrinsic_type_spec(spec, kinds, location)
    return (
        kinds.resolve_real_type(kind, location)
        if dtype == "real"
        else _SCALAR_TYPES.get((dtype, kind))
    )
