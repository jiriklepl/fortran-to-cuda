"""Write expressions of small arrays one element at a time."""

import copy
from collections.abc import Callable, Iterator, Sequence
from itertools import product

from fparser.two import Fortran2003
from fparser.two.utils import Base

from compiler.frontend.syntax import parse_alone

# Numeric operations common to Helper assignments and reductions.
ELEMENT_OPERATIONS = frozenset(
    {
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        "Level_3_Expr",
        "Actual_Arg_Spec_List",
        "Real_Literal_Constant",
        "Int_Literal_Constant",
        "Signed_Real_Literal_Constant",
        "Signed_Int_Literal_Constant",
    }
)


def list_element_places(bounds: Sequence[tuple[int, int]]) -> Iterator[str]:
    """List subscript tuples in array element order, first subscript fastest."""
    axes = (range(low, high + 1) for low, high in reversed(bounds))
    for indices in product(*axes):
        yield ",".join(map(str, reversed(indices)))


def rewrite_element(
    value: object, place: str, read_term: Callable[[Base], str | Base | None]
) -> object:
    """
    Copy a whole-array expression for one element, e.g. 2*b becomes 2*b(2,1).

    For each term, read_term gives an array name to subscript, a scalar
    expression to use as is, or None to rewrite the operands.
    """
    if isinstance(value, (tuple, list)):
        return type(value)(
            rewrite_element(part, place, read_term) for part in value
        )
    if not isinstance(value, Base):
        return value

    term = read_term(value)
    if isinstance(term, str):
        return parse_alone(Fortran2003.Part_Ref, f"{term}({place})")
    if term is not None:
        return term

    result = copy.copy(value)
    if hasattr(value, "items"):
        result.items = tuple(
            rewrite_element(part, place, read_term) for part in value.items
        )
    return result
