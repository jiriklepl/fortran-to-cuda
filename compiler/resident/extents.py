"""
Tell whether only the run decides the extent of a section.

The front end takes ``u(first(i):first(i) + 2)`` as three elements. It writes
each bound as a sum of terms, lets equal terms cancel and refuses a section
where one is left (see ``collect_integer_terms`` in ``frontend.lowering``).
The forms here do the same, and count at least the terms as equal that the
front end does: ``n*k`` and ``k*n`` have one text, and so have ``k*k`` and
``k**2``. A term with a value that only the front end may know, as in
``k*kind(x)``, may be equal to any other.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    get_actual_value,
    get_keyword,
    get_operator,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_operands,
    unwrap_parentheses,
)
from compiler.ir.integers import truncate_quotient
from compiler.ir.intrinsics import ARRAY_INQUIRIES, MODEL_INQUIRIES
from compiler.resident.routines import Declaration, list_names_in, normalize

from .forms import Form, parse_expression, read_form
from .named_constants import IntegerConstants
from .names import Names, list_path_parts, list_subscripts

# The highest power that is written as a product.
_HIGHEST_POWER = 16

# Joins the factors of a term, and stands in no expression.
_TIMES = " x "

# Stands among the variables in a term for a constant that the front end may
# evaluate and the forms do not, such as ``mod(7, 4)``.
# It evaluates no REAL, no element of an array and no named constant without a
# value here.
_UNKNOWN = ""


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
        The answer is no where the terms may cancel with a value that only the
        front end knows.
        """
        low, high, stride = (
            self._read(parse_expression(text))
            for text in (first, last, step or "1")
        )
        return _varies(high.add(low, -1)) or _varies(stride)

    def has_constant_shape(self, name: str) -> bool:
        """
        Check whether an array is declared with constant bounds.

        Those of a module's array and of a named constant always are, where
        the declaration gives any. The routine may not see the names in them.
        """
        found = self.names.find(name)
        return found is not None and self._has_constant_axes(
            found, always=self._is_in_module(name)
        )

    def _is_in_module(self, name: str) -> bool:
        return self.names.find_module_variable(name) is not None

    def _has_constant_axes(self, found: Declaration, *, always: bool) -> bool:
        """
        Check whether a declaration gives an array constant bounds.

        ``always`` tells that Fortran allows no others where it stands, such
        as in a module.
        """
        if not found.axes:
            return False
        return "parameter" in found.attributes or all(
            bound not in {"", "*"} and (always or self._is_constant(bound))
            for axis in found.axes
            for bound in axis
        )

    def _is_constant(self, text: str) -> bool:
        return not _list_varying_terms(self._read(parse_expression(text)))

    def _is_variable(self, name: str) -> bool:
        found = self.names.find(name)
        return found is not None and "parameter" not in found.attributes

    def _read(self, node: Base) -> Form:
        """
        Read an expression as a form with the values of its integer constants.

        One that is not understood, such as ``k == 1``, is a term by its text.
        """
        form = self._find_form(unwrap_parentheses(node))
        if form is not None:
            return form
        variables = filter(self._is_variable, list_names_in(node))
        return _make_term(normalize(node), {*variables, _UNKNOWN})

    def _find_form(self, node: Base) -> Form | None:
        kind = kind_of(node)
        if kind == "Name":
            return self._read_name(node)
        if kind == "Int_Literal_Constant":
            return read_form(node, strict=True)
        if kind == "Real_Literal_Constant":
            return _make_term(normalize(node), ())
        if kind in {
            "Level_2_Unary_Expr",
            "Level_2_Expr",
            "Add_Operand",
            "Mult_Operand",
        }:
            operands = [self._read(operand) for operand in list_operands(node)]
            operator = get_operator(node)
            if len(operands) == 1:
                return operands[0].multiply(-1 if operator == "-" else 1)
            left, right = operands
            return _combine(left, operator, right)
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
        if found is None or not found.dtype:
            # The second is the name that an inquiry such as ``kind(x)`` has.
            return _make_term(name, {_UNKNOWN})
        if self._is_variable(name):
            return _make_term(name, {name})

        value = self.constants.evaluate_bound(
            node, self.names.scope, any_kind=True
        )
        return _make_term(name, ()) if value is None else Form(constant=value)

    def _read_reference(self, parts: Sequence[Base]) -> Form:
        """Read an element, a component or a function's result."""
        base, *_ = parts
        name = (
            str(base).lower()
            if kind_of(base) == "Name"
            else get_reference_name(base)
        )
        variables = {name} if self._is_variable(name) else set[str]()

        written: list[str] = []
        for part in parts:
            if kind_of(part) == "Name":
                written.append(str(part).lower())
                continue
            forms = list(map(self._read, list_subscripts(part)))
            written.append(_write_call(get_reference_name(part), forms))
            variables.update(*(form.list_names() for form in forms))
        if not variables and self.names.find(name) is None:
            variables = {_UNKNOWN}
        return _make_term("%".join(written), variables)

    def _read_intrinsic(self, node: Base) -> Form | None:
        name = get_reference_name(node)
        if name in MODEL_INQUIRIES:
            # Such as ``kind(x)``, whose value is constant whatever ``x`` is.
            return _make_term(normalize(node), {_UNKNOWN})

        arguments = list_actual_arguments(node)
        if name in ARRAY_INQUIRIES:
            return self._read_inquiry(name, arguments)
        if name == "int":
            # The kind of the result makes no difference.
            return self._read(arguments[0])

        forms = list(map(self._read, arguments))
        if name in {"min", "max"}:
            distinct = {form.write_expression(): form for form in forms}
            if len(distinct) == 1:
                return forms[0]
            if not any(form.terms for form in forms):
                choose = min if name == "min" else max
                return Form(constant=choose(form.constant for form in forms))
            forms = [distinct[text] for text in sorted(distinct)]
        variables = {item for form in forms for item in form.list_names()}
        return _make_term(_write_call(name, forms), variables or {_UNKNOWN})

    def _read_inquiry(
        self, name: str, arguments: Sequence[Base]
    ) -> Form | None:
        """Read ``size(a)``, ``size(a, 1)`` or ``size(a%b, dim=1)``."""
        array, *others = arguments
        if len(others) > 1:
            return None

        asked = normalize(array)
        *holders, last = list_path_parts(array)
        if kind_of(last) != "Name":
            # Such as the section ``a(:, 1)``.
            return None
        found = (
            self.names.locate_reference(array)
            if holders
            else self.names.locate(asked)
        )

        if others:
            keyword = get_keyword(others[0]) or "dim"
            if keyword.lower() != "dim":
                return None
            dimension = self._read(get_actual_value(others[0]))
        elif found is None:
            return None
        else:
            # 0 stands for all dimensions together.
            dimension = Form(constant=1 if found.declaration.rank == 1 else 0)

        # Those that a type gives its components are constant too.
        fixed = found is not None and self._has_constant_axes(
            found.declaration,
            always=bool(holders) or self._is_in_module(asked),
        )
        return _make_term(
            f"{name}({asked},{dimension.write_expression()})",
            () if fixed else {asked, *dimension.list_names()},
        )


def _make_term(text: str, variables: Iterable[str]) -> Form:
    """Make the form of one term. Without variables, it is a constant."""
    return Form({text: 1}, 0, {text: frozenset(variables)})


def _list_varying_terms(form: Form) -> list[frozenset[str]]:
    """List the names in each term that names a variable."""
    return [names for names in form.inside.values() if names - {_UNKNOWN}]


def _varies(form: Form) -> bool:
    """
    Check whether the value of a form surely varies.

    One term with a variable does. Several may still cancel if one of them has
    an unknown value in it, as ``3*k`` and ``k*mod(7, 4)`` do.
    """
    terms = _list_varying_terms(form)
    return len(terms) == 1 or (
        bool(terms) and not any(_UNKNOWN in names for names in terms)
    )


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


def _divide(left: Form, right: Form) -> Form | None:
    if not right.terms:
        if right.constant == 0:
            return None
        if right.constant == 1:
            return left
        if not left.terms:
            return Form(
                constant=truncate_quotient(left.constant, right.constant)
            )
    return _make_term(
        f"({left.write_expression()})/({right.write_expression()})",
        left.list_names() | right.list_names(),
    )


def _raise(base: Form, exponent: Form) -> Form:
    if not exponent.terms and 0 <= exponent.constant <= _HIGHEST_POWER:
        return _multiply([base] * exponent.constant)
    return _make_term(
        f"({base.write_expression()})**({exponent.write_expression()})",
        base.list_names() | exponent.list_names(),
    )
