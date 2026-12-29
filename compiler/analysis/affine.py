"""Integer expressions and signed remainders for ISL iteration sets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

from compiler.ir import (
    Expr,
    IntrinsicCall,
    Literal,
    Reference,
    ScalarType,
    Size,
    Symbol,
    list_referenced_symbols,
)
from compiler.ir.integers import LinearTerms, collect_linear_terms

# The first letter of the extent of an array, which is never negative.
_SIZE = "d"


def name_value(symbol: Symbol) -> str:
    """
    Name the parameter that stands for the value an integer scalar has when the
    routine starts.

    For the symbol with the id 3: ``p3``.
    """
    return f"p{symbol.id}"


def name_size(symbol: Symbol, dimension: int) -> str:
    """
    Name the parameter that stands for the extent of an array along a
    dimension, counted from one.

    For the first dimension of the symbol with the id 3: ``d3_1``.
    """
    return f"{_SIZE}{symbol.id}_{dimension}"


class Remainder(NamedTuple):
    """Fortran MOD of a modeled integer by a positive literal."""

    dividend: Affine
    divisor: int


@dataclass
class Constraints:
    """Bind each signed remainder once in the constraint that uses it."""

    names: dict[Remainder, str] = field(default_factory=dict)
    definitions: list[str] = field(default_factory=list)

    def render(self, value: Affine) -> str:
        parts = [str(value.constant)]
        for term, coefficient in (*value.terms, *value.remainders):
            if isinstance(term, str):
                name = term
            else:
                if term not in self.names:
                    dividend = self.render(term.dividend)
                    c = term.divisor
                    r = f"rem{len(self.names)}"
                    self.names[term] = r
                    self.definitions.append(
                        f"(({dividend}) - {r}) mod {c} = 0 and "
                        f"((({dividend}) >= 0 and 0 <= {r} < {c}) or "
                        f"(({dividend}) < 0 and -{c} < {r} <= 0))"
                    )
                name = self.names[term]
            parts.append(f"{coefficient}*{name}")
        return " + ".join(parts)

    def bind(self, condition: str) -> str:
        if not self.names:
            return condition
        names = ",".join(self.names.values())
        facts = " and ".join(self.definitions)
        return f"(exists {names}: {facts} and ({condition}))"


@dataclass(frozen=True)
class Affine:
    """
    An integer value: a constant plus multiples of named unknowns.

    The unknowns are the parameters and the axes of the sets of ISL.
    ``Affine(2, (("p3", 1), ("q0", -1)))`` is ``2 + p3 - q0``.
    """

    constant: int = 0

    # Each unknown by its name, with its coefficient.
    terms: tuple[tuple[str, int], ...] = ()
    remainders: tuple[tuple[Remainder, int], ...] = ()

    @classmethod
    def make_from_terms(
        cls, constant: int, terms: Mapping[str | Remainder, int]
    ) -> Affine:
        return cls(
            constant,
            tuple(
                sorted(
                    (k, v) for k, v in terms.items() if isinstance(k, str) and v
                )
            ),
            tuple(
                (k, v)
                for k, v in terms.items()
                if isinstance(k, Remainder) and v
            ),
        )

    def list_names(self) -> Iterator[str]:
        for name, _ in self.terms:
            yield name
        for term, _ in self.remainders:
            yield from term.dividend.list_names()

    @classmethod
    def make_variable(cls, name: str) -> Affine:
        """Make the value of the parameter or the axis of that name."""
        return cls(terms=((name, 1),))

    def add(self, other: Affine) -> Affine:
        terms: dict[str | Remainder, int] = dict(
            (*self.terms, *self.remainders)
        )
        for name, coefficient in (*other.terms, *other.remainders):
            terms[name] = terms.get(name, 0) + coefficient
        return Affine.make_from_terms(self.constant + other.constant, terms)

    def scale(self, factor: int) -> Affine:
        return Affine(
            self.constant * factor,
            tuple((k, v * factor) for k, v in self.terms if v * factor),
            tuple((k, v * factor) for k, v in self.remainders if v * factor),
        )

    def __str__(self) -> str:
        assert not self.remainders
        return " + ".join(
            [
                str(self.constant),
                *(f"{value}*{name}" for name, value in self.terms),
            ]
        )


def convert_to_model(
    expression: Expr,
    environment: Mapping[Symbol, Affine],
    iterators: Mapping[Symbol, Affine],
) -> Affine | None:
    """
    Convert an integer expression to its affine value.

    The value is affine in the parameters and the axes that ``environment``
    and ``iterators`` give the scalars of the expression. Returns None where
    the expression has no such value.

    With ``n`` as the parameter ``p3`` and the loop variable ``i`` as the axis
    ``q0``, ``2 * i + n - 1`` becomes ``Affine(-1, (("p3", 1), ("q0", 2)))``.
    The extent ``size(a, 1)`` becomes the parameter that ``name_size`` names.
    """

    def convert_leaf(node: Expr) -> LinearTerms[str | Remainder] | None:
        if isinstance(node, Literal):
            return (
                LinearTerms({}, int(node.value))
                if node.dtype is ScalarType.INTEGER
                else None
            )

        if (
            isinstance(node, Reference)
            and node.symbol.dtype is ScalarType.INTEGER
            and not node.symbol.rank
        ):
            value = iterators.get(node.symbol, environment.get(node.symbol))
            return (
                None
                if value is None
                else LinearTerms(
                    dict((*value.terms, *value.remainders)), value.constant
                )
            )

        if (
            isinstance(node, IntrinsicCall)
            and node.name == "mod"
            and node.dtype is ScalarType.INTEGER
        ):
            dividend, divisor = node.arguments
            if isinstance(divisor, Literal) and int(divisor.value) > 1:
                value = convert_to_model(dividend, environment, iterators)
                if value is not None:
                    return LinearTerms(
                        {Remainder(value, int(divisor.value)): 1}, 0
                    )

        if isinstance(node, Size):
            return LinearTerms({name_size(node.symbol, node.dimension): 1}, 0)
        return None

    value = collect_linear_terms(expression, convert_leaf)
    return (
        None
        if value is None
        else Affine.make_from_terms(value.constant, value.terms)
    )


def convert_to_affine(
    expression: Expr,
    environment: Mapping[Symbol, Affine],
    iterators: Mapping[Symbol, Affine],
) -> Affine | None:
    """Keep only linear terms for scheduling, fusion and array footprints."""
    value = convert_to_model(expression, environment, iterators)
    return value if value is not None and not value.remainders else None


def convert_to_free_affine(expression: Expr) -> Affine | None:
    """
    Convert an integer expression to its affine value in the scalars it reads.

    Each scalar is a parameter of its own, as ``name_value`` names it. Returns
    None where the expression has no affine value.
    """
    return convert_to_affine(
        expression,
        {
            symbol: Affine.make_variable(name_value(symbol))
            for symbol in list_referenced_symbols(expression)
        },
        {},
    )
