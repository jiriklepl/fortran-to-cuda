"""Iteration sets for loops whose bounds depend on earlier iterators."""

from collections.abc import Sequence
from typing import NamedTuple

import islpy as isl

from compiler.ir import Loop, list_referenced_symbols
from compiler.ir.integers import evaluate_integer

from .affine import Affine, Constraints, convert_to_model, name_value


class Bounds(NamedTuple):
    iterator: str
    lower: Affine
    upper: Affine
    step: int


def has_initial_reads(loops: Sequence[Bounds]) -> bool:
    """A header may use earlier iterators but not their initial values."""
    pending = {loop.iterator for loop in loops}
    if len(pending) != len(loops):
        return True
    for loop in loops:
        if any(
            pending.intersection(bound.list_names())
            for bound in (loop.lower, loop.upper)
        ):
            return True
        pending.remove(loop.iterator)
    return False


def model_bounds(loops: Sequence[Loop]) -> list[Bounds] | None:
    """Read counted loops whose longest row can be found before launch."""
    result = []
    for loop in loops:
        step = evaluate_integer(loop.make_step_expression())
        environment = {
            symbol: Affine.make_variable(name_value(symbol))
            for bound in (loop.lower, loop.upper)
            for symbol in list_referenced_symbols(bound)
        }
        low = convert_to_model(loop.lower, environment, {})
        high = convert_to_model(loop.upper, environment, {})
        if low is None or high is None or not step:
            return None
        result.append(Bounds(name_value(loop.iterator), low, high, step))
    return None if has_initial_reads(result) else result


def make_iteration_set(
    loops: Sequence[Bounds], outputs: Sequence[Affine]
) -> isl.Set:
    """Project the iterations onto output values, ignoring any IF masks."""
    terms = Constraints()
    predicates = []
    parameters: set[str] = set()
    indices = []
    for loop in loops:
        i = loop.iterator
        indices.append(i)
        low = terms.render(loop.lower)
        high = terms.render(loop.upper)
        parameters.update(loop.lower.list_names())
        parameters.update(loop.upper.list_names())
        relation = "<=" if loop.step > 0 else ">="
        predicates.append(f"({low}) {relation} {i} {relation} ({high})")
        if abs(loop.step) > 1:
            predicates.append(f"({i}-({low})) mod {abs(loop.step)}=0")
    result = []
    for index, value in enumerate(outputs):
        parameters.update(value.list_names())
        name = f"out{index}"
        result.append(name)
        predicates.append(f"{name} = {terms.render(value)}")
    prefix = ",".join(sorted(parameters.difference(indices)))
    condition = terms.bind(" and ".join(predicates))
    return isl.Set(
        f"[{prefix}] -> {{ [{','.join(result)}] : exists {','.join(indices)}: {condition} }}"
    )


def compute_maximum_trips(loops: Sequence[Bounds]) -> isl.AstExpr:
    """
    Return the longest row as an expression in the invariant parameters.

    For `do j=1,n` around `do i=j+1,n`, maximize i-j-1 and add one.
    There are no iterations for n <= 1, so extend the answer by zero.
    """
    inner = loops[-1]
    distance = Affine.make_variable(inner.iterator).add(inner.lower.scale(-1))
    if inner.step < 0:
        distance = distance.scale(-1)
    last = make_iteration_set(loops, [distance]).dim_max(0)
    context = isl.Set.universe(last.domain().get_space())
    zero = isl.PwAff.val_on_domain(context, isl.Val.zero(isl.DEFAULT_CONTEXT))
    count = last.scale_down_val(abs(inner.step)).floor().add_constant_val(1)
    return isl.AstBuild.from_context(context).expr_from_pw_aff(
        count.union_max(zero)
    )
