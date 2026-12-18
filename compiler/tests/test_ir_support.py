"""The tests' helper that narrows an IR value to one of its classes."""

import pytest

from compiler.ir import Literal, Reference, ScalarType
from compiler.tests.ir_support import narrow


def test_narrow_returns_value_of_kind():
    literal = Literal("1", ScalarType.INTEGER)
    assert narrow(literal, Literal) is literal


def test_narrow_names_both_classes_when_value_is_another():
    literal = Literal("1", ScalarType.INTEGER)
    with pytest.raises(AssertionError, match="expected Reference, got Literal"):
        narrow(literal, Reference)
