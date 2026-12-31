"""
Tell whether only the run decides the extent of a section.

The front end takes ``u(first(i):first(i) + 2)`` as three elements. It writes
each bound as a sum of terms, lets equal terms cancel and refuses a section
where one is left (see ``collect_integer_terms`` in ``frontend.lowering``).
The forms here do the same, and count at least the terms as equal that the
front end does: ``n*k`` and ``k*n`` have one text, and so have ``k*k`` and
``k**2``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    get_reference_name,
    kind_of,
    list_actual_arguments,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES, MODEL_INQUIRIES
from compiler.resident.routines import normalize

from .forms import Form, parse_expression
from .named_constants import IntegerConstants
from .names import Names, list_path_parts, list_subscripts

# The highest power that is written as a product.
_HIGHEST_POWER = 16


@dataclass(frozen=True)
class Extents:
    """Reads the bounds of sections in one routine."""

    names: Names
    constants: IntegerConstants

    def is_open(self, first: str, last: str, step: str | None) -> bool:
        """
        Check whether an extent surely depends on the run.

        It does for ``1`` and ``n``, and not for ``(k - 1)*nb + 1`` and
        ``k*nb`` with a named constant ``nb``.
        The answer is no where a part of a bound is not understood.
        """
        low, high, stride = (
            self._read(parse_expression(text))
            for text in (first, last, step or "1")
        )
        if low is None or high is None or stride is None:
            return False

        # The names of a form are the variables in the terms that are left.
        return bool(high.add(low, -1).list_names() or stride.list_names())

    def has_constant_shape(self, name: str) -> bool:
        """
        Check whether an array is declared with constant bounds.

        Those of a module's array and of a named constant always are, where
        the declaration gives any. The routine may not see the names in them.
        """
        found = self.names.find(name)
        if found is None or not found.axes:
            return False
        if "parameter" in found.attributes:
            return True

        in_module = self.names.find_module_variable(name) is not None
        return all(
            bound not in {"", "*"} and (in_module or self._is_constant(bound))
            for axis in found.axes
            for bound in axis
        )

    def _is_constant(self, text: str) -> bool:
        form = self._read(parse_expression(text))
        return form is not None and not form.list_names()

    def _read(self, node: Base) -> Form | None:
        """
        Read an integer expression as a form with the values of its constants.

        A constant without a known value is a term that names no variable.
        Returns None for an expression that is not understood.
        """
        kind = kind_of(node)
        if kind == "Name":
            return self._read_name(node)
        if kind == "Int_Literal_Constant":
            return Form(constant=int(node.items[0]))
        if kind == "Parenthesis":
            return self._read(node.items[1])
        if kind == "Level_2_Unary_Expr":
            operator, operand = node.items
            form = self._read(operand)
            return (
                form.multiply(-1 if operator == "-" else 1)
                if form is not None
                else None
            )
        if kind in {"Level_2_Expr", "Add_Operand", "Mult_Operand"}:
            left, operator, right = node.items
            operands = self._read(left), self._read(right)
            if operands[0] is None or operands[1] is None:
                return None
            return _combine(operands[0], operator, operands[1])
        if kind == "Intrinsic_Function_Reference":
            return self._read_intrinsic(node)
        if kind in {"Part_Ref", "Function_Reference"}:
            return self._read_reference([node])
        if kind == "Data_Ref":
            return self._read_reference(list_path_parts(node))
        return None

    def _read_name(self, node: Base) -> Form:
        name = str(node).lower()
        found = self.names.find(name)
        if found is None:
            return _make_term(name, ())
        if "parameter" not in found.attributes:
            return _make_term(name, (name,))

        value = self.constants.evaluate_bound(node, self.names.scope)
        return _make_term(name, ()) if value is None else Form(constant=value)

    def _read_reference(self, parts: Sequence[Base]) -> Form | None:
        """Read an element, a component or a function's result."""
        base, *_ = parts
        name = (
            str(base).lower()
            if kind_of(base) == "Name"
            else get_reference_name(base)
        )
        found = self.names.find(name)
        variables = (
            {name}
            if found is not None and "parameter" not in found.attributes
            else set()
        )

        written: list[str] = []
        for part in parts:
            if kind_of(part) == "Name":
                written.append(str(part).lower())
                continue
            forms = self._read_all(list_subscripts(part))
            if forms is None:
                return None
            written.append(_write_call(get_reference_name(part), forms))
            variables.update(*(form.list_names() for form in forms))
        return _make_term("%".join(written), variables)

    def _read_intrinsic(self, node: Base) -> Form | None:
        name = get_reference_name(node)
        if name in MODEL_INQUIRIES:
            # Such as ``kind(x)``, whose value is constant whatever ``x`` is.
            return _make_term(normalize(node), ())

        arguments = list_actual_arguments(node)
        if name in ARRAY_INQUIRIES:
            return self._read_inquiry(name, arguments)

        forms = self._read_all(arguments)
        if not forms:
            return None
        if name == "int":
            return forms[0]
        if name in {"min", "max"}:
            distinct = {form.write_expression(): form for form in forms}
            if len(distinct) == 1:
                return forms[0]
            if not any(form.terms for form in forms):
                choose = min if name == "min" else max
                return Form(constant=choose(form.constant for form in forms))
            forms = [distinct[text] for text in sorted(distinct)]
        return _make_term(
            _write_call(name, forms),
            {item for form in forms for item in form.list_names()},
        )

    def _read_inquiry(
        self, name: str, arguments: Sequence[Base]
    ) -> Form | None:
        """Read ``size(a)``, ``size(a, 1)`` or ``size(a, dim=1)``."""
        array, *others = arguments
        if len(others) > 1:
            return None

        found = self.names.find(normalize(array))
        dimension = Form(constant=1)
        if others:
            (given,) = others
            if kind_of(given) == "Actual_Arg_Spec":
                keyword, given = given.items
                if str(keyword).lower() != "dim":
                    return None
            read = self._read(given)
            if read is None:
                return None
            dimension = read
        elif found is None or found.rank != 1:
            return None

        asked = normalize(array)
        return _make_term(
            f"{name}({asked},{dimension.write_expression()})",
            set()
            if self.has_constant_shape(asked)
            else {asked, *dimension.list_names()},
        )

    def _read_all(self, nodes: Iterable[Base]) -> list[Form] | None:
        """Read all expressions. Returns None if one is not understood."""
        forms: list[Form] = []
        for node in nodes:
            form = self._read(node)
            if form is None:
                return None
            forms.append(form)
        return forms


def _make_term(text: str, variables: Iterable[str]) -> Form:
    return Form({text: 1}, 0, {text: frozenset(variables)})


def _write_call(name: str, arguments: Iterable[Form]) -> str:
    written = ",".join(form.write_expression() for form in arguments)
    return f"{name}({written})"


def _combine(left: Form, operator: str, right: Form) -> Form | None:
    """Combine two operands, or return None for an unknown operator."""
    if operator in {"+", "-"}:
        return left.add(right, 1 if operator == "+" else -1)
    if operator == "*":
        return _multiply([left, right])
    if operator == "/":
        return _divide(left, right)
    if operator == "**":
        return _raise(left, right)
    return None


def _multiply(factors: Iterable[Form]) -> Form:
    """
    Multiply forms. Factors that are no constant make one term.

    ``2*k`` counts as the two factors ``2`` and ``k``.
    """
    constant = 1
    others: list[Form] = []
    for factor in factors:
        if not factor.terms:
            constant *= factor.constant
        elif len(factor.terms) == 1 and factor.constant == 0:
            ((part, count),) = factor.terms.items()
            constant *= count
            others.append(factor.keep_only(part))
        else:
            others.append(factor)
    if len(others) < 2:
        return (others[0] if others else Form(constant=1)).multiply(constant)

    # The factors of a product that is a factor itself are listed beside the
    # others, so that ``k*(k*n)`` has the text of ``k*k*n``.
    written = sorted(
        piece
        for form in others
        for piece in form.write_expression().split(_TIMES)
    )
    return _make_term(
        _TIMES.join(written),
        {name for form in others for name in form.list_names()},
    ).multiply(constant)


# Joins the factors of a term, and stands in no expression.
_TIMES = " x "


def _divide(left: Form, right: Form) -> Form | None:
    if not right.terms:
        if right.constant == 0:
            return None
        if right.constant == 1:
            return left
        if not left.terms:
            quotient = abs(left.constant) // abs(right.constant)
            same_sign = (left.constant < 0) == (right.constant < 0)
            return Form(constant=quotient if same_sign else -quotient)
    return _make_term(
        f"({left.write_expression()})/({right.write_expression()})",
        left.list_names() | right.list_names(),
    )


def _raise(base: Form, exponent: Form) -> Form:
    if not exponent.terms and 1 <= exponent.constant <= _HIGHEST_POWER:
        return _multiply([base] * exponent.constant)
    return _make_term(
        f"({base.write_expression()})**({exponent.write_expression()})",
        base.list_names() | exponent.list_names(),
    )
