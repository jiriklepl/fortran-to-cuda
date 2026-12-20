"""
The INTEGER constants of a scope and the kinds they select, under the supported
ABI model.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import find_sole_actual
from compiler.frontend.syntax import (
    find_kind_selector,
    get_intrinsic_type_spec,
    get_literal_kind,
    get_literal_value,
    kind_of,
)
from compiler.frontend.uses import read_use_statement
from compiler.ir import (
    Binary,
    CompilationError,
    ScalarType,
    SourceLocation,
    Unary,
)
from compiler.ir.integers import evaluate_integer, make_integer
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND, REAL_OF_KIND

# Kinds exported by the intrinsic modules on the GNU Fortran LP64 ABI.
INTRINSIC_KINDS = {
    "iso_fortran_env": {
        "int8": 1,
        "int16": 2,
        "int32": 4,
        "int64": 8,
        "real32": 4,
        "real64": 8,
    },
    "iso_c_binding": {
        "c_float": 4,
        "c_double": 8,
        "c_signed_char": 1,
        "c_short": 2,
        "c_int": 4,
        "c_long": 8,
        "c_long_long": 8,
        "c_size_t": 8,
        "c_intmax_t": 8,
        "c_intptr_t": 8,
        "c_ptrdiff_t": 8,
        "c_int_fast8_t": 1,
        "c_int_fast16_t": 8,
        "c_int_fast32_t": 8,
        "c_int_fast64_t": 8,
        "c_int_fast128_t": 16,
        **{
            f"c_int{prefix}{bits}_t": bits // 8
            for prefix in ("", "_least")
            for bits in (8, 16, 32, 64, 128)
        },
    },
}

# Further intrinsic kinds that can select an INTEGER literal by value.
_LITERAL_KINDS = {
    "iso_fortran_env": {
        **INTRINSIC_KINDS["iso_fortran_env"],
        "atomic_int_kind": 4,
        "atomic_logical_kind": 4,
        "real128": 16,
    },
    "iso_c_binding": {
        **INTRINSIC_KINDS["iso_c_binding"],
        "c_bool": 1,
        "c_char": 1,
        "c_float128": 16,
        "c_long_double": 10,
        "c_float_complex": 4,
        "c_double_complex": 8,
        "c_long_double_complex": 10,
        "c_float128_complex": 16,
    },
}

# Decimal exponent ranges by INTEGER kind under the GNU Fortran LP64 ABI.
_INTEGER_RANGES = {1: 2, 2: 4, 4: 9, 8: 18, 16: 38}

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
    return dict(_list_kind_imports(node, integer_literal=False))


def _list_kind_imports(
    node: Base, *, integer_literal: bool
) -> Iterator[tuple[str, IntrinsicKind]]:
    """Yield each import, including distinct kinds under one local name."""
    if kind_of(node) != "Use_Stmt":
        return

    use = read_use_statement(node)
    kinds = _LITERAL_KINDS if integer_literal else INTRINSIC_KINDS
    available = kinds.get(use.module, {})
    if not available or use.nature == "non_intrinsic":
        return

    # Without ONLY every name of the module comes, a renamed one only under its
    # new name. With ONLY, ``only: real64, wp => real64`` brings both.
    if not use.only:
        renamed = {item.remote for item in use.items if item.renamed}
        for name, kind in available.items():
            if name not in renamed:
                yield name, IntrinsicKind(use.module, name, kind)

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
        integer_literal: bool = False,
    ):
        self.parent = parent
        self._integer_literal = integer_literal
        self._specification = specification
        self._declared_kinds: dict[str, Base] = {}

        # The names a specification imports or declares, each with its value or
        # expression if it is a default INTEGER constant, else None.
        self.values: dict[str, KindValue | None] = {}
        imported: dict[str, IntrinsicKind] = {}
        for node in getattr(specification, "content", ()):
            if kind_of(node) == "Use_Stmt":
                for local, item in _list_kind_imports(
                    node, integer_literal=integer_literal
                ):
                    if (
                        integer_literal
                        and imported.setdefault(local, item) != item
                    ):
                        self.values[local] = None
                    elif not integer_literal or local not in self.values:
                        self.values[local] = item.kind
            elif kind_of(node) == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                parameter = any(
                    str(item).upper() == "PARAMETER"
                    for item in getattr(attributes, "items", ())
                )
                integer = False
                if kind_of(dtype) == "Intrinsic_Type_Spec":
                    dtype_name, _ = dtype.items
                    integer = dtype_name == "INTEGER"

                selector = find_kind_selector(dtype) if integer else None

                for entity in entities.items:
                    name, dimensions, length, initializer = entity.items
                    value = None
                    if (
                        parameter
                        and integer
                        and (selector is None or integer_literal)
                        and dimensions is None
                        and length is None
                        and initializer
                    ):
                        value = initializer.items[1]
                        if selector is not None:
                            self._declared_kinds[str(name).lower()] = selector
                    self.values[str(name).lower()] = value

    def has_constant(self, name: str) -> bool:
        if name in self.values:
            return self.values[name] is not None
        return self.parent is not None and self.parent.has_constant(name)

    def evaluate_constant(
        self,
        node: KindValue,
        location: SourceLocation,
        active: frozenset[str] = frozenset(),
    ) -> int:
        """
        Evaluate an INTEGER constant expression, such as ``2 * wp`` or
        ``kind(1.0d0)``.

        ``node`` is its syntax, the name of a constant or the value itself.
        ``active`` holds the names of the constants that are being evaluated, so
        that one defined by itself is found. An expression that is no supported
        constant raises ``CompilationError`` at ``location``.
        """
        kind = kind_of(node)
        if isinstance(node, int):
            return node
        if kind == "Name" or isinstance(node, str):
            return self._evaluate_named(str(node).lower(), location, active)
        if kind == "Int_Literal_Constant":
            selector = get_literal_kind(node)
            if selector is not None and self._integer_literal:
                self._require_integer_kind(selector, location, active)
            if selector is None or self._integer_literal:
                return int(get_literal_value(node))
        if kind == "Parenthesis":
            return self.evaluate_constant(node.items[1], location, active)
        if kind == "Intrinsic_Function_Reference":
            value = self._evaluate_literal_kind(node, location, active)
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
        self, name: str, location: SourceLocation, active: frozenset[str]
    ) -> int:
        """
        Evaluate a name: digits, or a constant of this scope or of one around
        it.
        """
        if name.isdigit():
            return int(name)

        if name in active:
            raise CompilationError(f"cyclic kind parameter {name}", location)

        if name not in self.values and self.parent is not None:
            return self.parent.evaluate_constant(name, location, active)

        value = self.values.get(name)
        if value is not None:
            active = active | {name}
            selector = self._declared_kinds.get(name)
            if (
                selector is None
                or self.evaluate_constant(selector, location, active)
                == DEFAULT_KIND
            ):
                return self.evaluate_constant(value, location, active)

        raise CompilationError(
            f"unresolved INTEGER kind parameter {name}", location
        )

    def _evaluate_literal_kind(
        self, node: Base, location: SourceLocation, active: frozenset[str]
    ) -> int | None:
        """
        Evaluate KIND of a literal or SELECTED_INT_KIND of a decimal range.

        Returns None for any other intrinsic reference.
        """
        name, arguments = node.items
        if self._integer_literal and str(name).upper() == "SELECTED_INT_KIND":
            decimal = find_sole_actual(arguments, "r")
            if decimal is None:
                return None

            requested = self.evaluate_constant(decimal, location, active)
            for kind, digits in _INTEGER_RANGES.items():
                if requested <= digits:
                    return kind
            return -1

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
    def _literal_kinds(self) -> KindScope:
        """Resolve INTEGER literal selectors without widening other uses."""
        return KindScope(
            self._specification,
            self.parent._literal_kinds if self.parent else None,
            integer_literal=True,
        )

    def check_integer_literal_kind(
        self, selector: KindValue, location: SourceLocation
    ) -> None:
        """Reject INTEGER literal kinds unavailable in GNU Fortran."""
        self._literal_kinds._require_integer_kind(
            selector, location, frozenset()
        )

    def _require_integer_kind(
        self,
        selector: KindValue,
        location: SourceLocation,
        active: frozenset[str],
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
