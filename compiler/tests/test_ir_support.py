"""Narrow and interpret IR values in compiler tests."""

import pytest

from compiler.ir import Binary, Literal, Reference, ScalarType, Size, Symbol
from compiler.tests.ir_support import evaluate, lower_name, make_integer, narrow


def test_narrow_returns_value_of_kind():
    literal = Literal("1", ScalarType.INTEGER)
    assert narrow(literal, Literal) is literal


def test_narrow_names_both_classes_when_value_is_another():
    literal = Literal("1", ScalarType.INTEGER)
    with pytest.raises(AssertionError, match="expected Reference, got Literal"):
        narrow(literal, Reference)


def test_division_truncates_only_integer_quotients_toward_zero():
    five = Literal("5.0", ScalarType.REAL)
    two = Literal("2.0", ScalarType.REAL)
    assert evaluate(Binary("/", make_integer(-5), make_integer(2)), {}) == -2
    assert evaluate(Binary("/", five, two), {}) == 2.5
    assert evaluate(Binary("/", five, make_integer(2)), {}) == 2.5


def test_lookup_uses_exact_names_unless_caller_selects_another_key():
    n = Symbol(0, "N", ScalarType.INTEGER)
    array = Symbol(1, "A", ScalarType.REAL, rank=1)
    expression = Binary("+", Reference(n), Size(array, 1))
    scalars = {"N": 4, "n": 2, n: 1}
    extents = {"A": (40,), "a": (20,), array: (10,)}
    assert evaluate(expression, scalars, extents=extents) == 44
    assert evaluate(expression, scalars, extents=extents, key=lower_name) == 22
    assert (
        evaluate(
            expression, scalars, extents=extents, key=lambda symbol: symbol
        )
        == 11
    )
    with pytest.raises(KeyError):
        evaluate(Reference(n), {"n": 2})
    with pytest.raises(KeyError):
        evaluate(Size(array, 1), {}, extents={"a": (20,)})
