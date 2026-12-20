"""
Which routines of the sources a call may reach.

A call names its routine, goes through a binding of a derived type, or through a
dummy procedure. Each is resolved as far as the sources say, and never to less
than the call reaches.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Call_Stmt,
    Function_Reference,
    Part_Ref,
    Structure_Constructor,
)
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import Actual, pair_actuals
from compiler.frontend.call_bindings import find_called_procedure
from compiler.frontend.component_bindings import find_member, find_source_scope
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    get_designator,
    kind_of,
    list_actual_arguments,
    list_prefix_specs,
    list_reference_parts,
    require_header,
)
from compiler.ir import CompilationError
from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_syntax import DERIVED_TYPE, FUNCTION_NAMES


def find_bound_targets(
    facts: ExportFacts, declared: str | None, name: str
) -> set[tuple[str, bool]] | None:
    """
    Find what a call through the binding ``name`` of an object may reach.

    ``declared`` is the declared type of the object. Returns the routines, each
    with whether the object is passed as its first argument, or None if unknown.

    The object may be of the declared type, where the binding may be inherited
    from any type it extends, or of a type that extends it and binds the name
    anew. With no declared type (the object is a component, say) every type of
    the sources counts. That is more than the call reaches and never less.
    """
    bound = facts.bound_procedures
    owners = {owner for owner, _name in (*bound["specific"], *bound["generic"])}
    if declared is not None:
        parents = bound["parents"]
        extended = set(
            compute_closure([declared], lambda owner: parents.get(owner, ()))
        )
        children = invert_edges(parents)
        owners &= extended | set(
            compute_closure(
                [declared], lambda owner: children.get(owner, set()) - extended
            )
        )

    names = compute_closure(
        [name],
        lambda current: [
            generic
            for owner in owners
            for generic in bound["generic"].get((owner, current), ())
        ],
    )
    specific = [
        bound["specific"].get((owner, current), set())
        for current in names
        for owner in owners
    ]
    if None in specific:
        return None
    return {
        target for found in specific if found is not None for target in found
    }


def find_routine(analysis: SourceEffects, name: str | None) -> Routine | None:
    """
    Find the routine of the sources that a qualified name names.

    Returns None where it names none, and for no name.
    """
    return (
        analysis.routines.get(name) or analysis.numerical_helpers.get(name)
        if name is not None
        else None
    )


def bind_actuals(
    callee: Routine | None, actuals: Iterable[Base], first: int = 0
) -> Iterator[Actual[Binding]]:
    """Look up each actual argument's dummy binding, including unknown calls."""
    dummies = callee.arguments if callee is not None else ()
    for value, name in pair_actuals(dummies, actuals, first):
        dummy = (
            callee.scope.bindings.get(name)
            if callee is not None and name is not None
            else None
        )
        yield Actual(value, dummy)


def list_writable_actuals(
    callee: Routine | None, actuals: Iterable[Base], first: int = 0
) -> Iterator[Base]:
    """Yield actual arguments the callee may change, including unknown calls."""
    for value, dummy in bind_actuals(callee, actuals, first):
        if dummy is None or dummy.intent != "in":
            yield value


def find_first_dummy(analysis: SourceEffects, name: str) -> Binding | None:
    """
    Find the first dummy argument of a routine of the sources.

    None where the routine has none, or is not known.
    """
    callee = find_routine(analysis, name)
    return (
        callee.scope.bindings.get(callee.arguments[0])
        if callee is not None and callee.arguments
        else None
    )


def _read_type_spec(binding: Binding) -> str:
    """
    Read the **Type spec** of a variable without spaces, in lower case:
    ``type(box)`` for ``TYPE (Box)``.
    """
    return binding.dtype.replace(" ", "").lower()


def _takes_type(facts: ExportFacts, dummy: Binding, variable: Binding) -> bool:
    """
    Tell whether a dummy argument takes ``variable``, of any rank.

    A ``class(box)`` dummy takes a ``box`` and every type that extends it, and
    a ``class(*)`` dummy takes any.
    """
    dummy_spec, variable_spec = (
        _read_type_spec(dummy),
        _read_type_spec(variable),
    )
    if dummy_spec == "class(*)":
        return True

    dummy_type = DERIVED_TYPE.fullmatch(dummy_spec)
    variable_type = DERIVED_TYPE.fullmatch(variable_spec)
    if dummy_type is None or variable_type is None:
        return dummy_spec == variable_spec and (
            None in (dummy.kind, variable.kind) or dummy.kind == variable.kind
        )

    if dummy_spec.startswith("type("):
        return dummy_type[1] == variable_type[1]

    parents = facts.bound_procedures["parents"]
    return dummy_type[1] in compute_closure(
        [variable_type[1]], lambda owner: parents.get(owner, ())
    )


def list_assigning_routines(
    facts: ExportFacts, routine: Routine, target: Binding | None
) -> list[str] | None:
    """
    List the routines that an assignment to ``target`` in ``routine`` may run as
    a defined assignment.

    They are the routines of the ``assignment(=)`` interfaces that ``routine``
    sees, and those that the type of ``target`` or a type it extends binds to
    ``assignment(=)``. Of them, those count whose first dummy argument takes
    the type of ``target``, of any rank: an elemental routine takes an array.
    Where the type of ``target`` is not known (None), every routine of the
    interfaces counts. None where what the type binds is not known.
    """
    analysis = facts.analysis
    candidates = list(analysis._list_candidates(routine.scope, "assignment(=)"))
    declared = (
        DERIVED_TYPE.fullmatch(_read_type_spec(target))
        if target is not None
        else None
    )
    if declared is not None:
        bound = find_bound_targets(facts, declared[1], "assignment(=)")
        if bound is None:
            return None

        candidates += sorted(name for name, _object_first in bound)

    return [
        name
        for name in candidates
        if target is None
        or (first := find_first_dummy(analysis, name)) is None
        or _takes_type(facts, first, target)
    ]


def may_be_ours(facts: ExportFacts, routine: Routine, name: str) -> bool:
    """
    Tell whether a call that did not resolve may still reach a routine of the
    sources.

    A routine given as a dummy argument may be any of them, and so may a
    pointer at a routine. Another name is one of them only if the sources
    define a routine of that name; else it is an intrinsic or a library's,
    which sees no array it is not handed.
    """
    return (
        name in routine.scope.procedure_arguments
        or name in facts.routine_pointers
        or name in facts.procedure_names
    )


def list_given_routines(
    facts: ExportFacts, routine: Routine, name: str
) -> tuple[str, ...]:
    """
    List the routines that a dummy procedure of ``routine`` stands for.

    They are what each call of the routine gives it, sorted. The sources are the
    whole application, so the calls of a routine are all in them, whatever name
    a USE or a generic interface calls it by. Empty where a call gives something
    other than the name of one routine of the sources, where no call is found,
    where a call may reach the routine through a binding of a type, or where the
    routine is given to another routine, which may then call it with anything.
    """
    if (
        name not in routine.arguments
        or name not in routine.scope.procedure_arguments
    ):
        return ()

    analysis, known = facts.analysis, facts.given_procedures
    key = (routine.qualified, name)
    if key in known:
        return known[key]

    known[key] = ()
    found: set[str] = set()
    for caller in {**analysis.routines, **analysis.numerical_helpers}.values():
        for call in (
            walk(caller.execution, Call_Stmt)
            if caller.execution is not None
            else ()
        ):
            arguments = list_actual_arguments(call)
            if any(
                kind_of(item) == "Name"
                and routine.qualified
                in analysis._list_candidates(caller.scope, item)
                for item in walk(arguments)
            ):
                return ()

            designator = get_designator(call)
            if kind_of(designator) != "Name":
                if routine.qualified in list_callees(facts, caller, call):
                    return ()
                continue

            targets = analysis._list_candidates(caller.scope, designator)
            if routine.qualified not in targets:
                continue
            if len(targets) != 1:
                return ()

            actual = next(
                (
                    value
                    for value, dummy in pair_actuals(
                        routine.arguments, arguments
                    )
                    if dummy == name
                ),
                None,
            )
            given = (
                analysis._list_candidates(caller.scope, actual)
                if actual is not None and kind_of(actual) == "Name"
                else []
            )
            if (
                len(given) != 1
                or str(actual).lower() in caller.scope.procedure_arguments
            ):
                return ()

            found.add(given[0])

    known[key] = tuple(sorted(found))
    return known[key]


def list_scope_nodes(scope: Scope) -> Iterator[Base]:
    """List the scopes for name resolution, innermost first."""
    yield scope.node
    while scope.parent is not None:
        scope = scope.parent
        yield scope.node


class DeclaredType(NamedTuple):
    """A data declaration, with its local type name for a derived type."""

    name: str | None
    scope: Scope


def find_object_type(
    analysis: SourceEffects, routine: Routine, designator: Base
) -> str | None:
    """
    Find the declared type of the object a type-bound procedure is called
    through.

    Returns the name of the type, or None where it is not known. The object
    is a variable, an element of one, or a component of either, to any depth:
    ``self%profiles%save`` is called through ``profiles``, whose type the
    type of ``self`` declares.
    """
    found = find_declared_type(analysis, routine, designator)
    if found is None or found.name is None:
        return None

    # A USE rename changes the local name, not the owner of the bindings.
    schema = analysis.derived_types.resolve(found.scope, found.name)
    return schema.name if schema is not None else found.name


def find_declared_type(
    analysis: SourceEffects, routine: Routine, designator: Base
) -> DeclaredType | None:
    """Find the declared type of a variable, element or data component."""
    parts = (
        list_reference_parts(designator)
        if kind_of(designator) == "Data_Ref"
        else [designator]
    )
    parts = [
        get_designator(part) if kind_of(part) == "Part_Ref" else part
        for part in parts
    ]
    if any(kind_of(part) != "Name" for part in parts):
        return None

    scope = find_source_scope(analysis, designator, routine.scope)
    declared = analysis._find_binding(scope, parts[0])
    if declared is None:
        return None

    scope, dtype = (
        declared.declaring_scope or scope,
        (declared.dtype or "").replace(" ", ""),
    )
    for part in parts[1:]:
        found = DERIVED_TYPE.fullmatch(dtype)
        member = (
            find_member(analysis, scope, f"type({found[1]})", str(part).lower())
            if found
            else None
        )
        if member is None:
            return None

        dtype, scope = member.dtype.replace(" ", ""), member.scope

    found = DERIVED_TYPE.fullmatch(dtype)
    return DeclaredType(found[1] if found else None, scope)


def list_callees(facts: ExportFacts, routine: Routine, call: Base) -> list[str]:
    """
    List the routines of the sources that a call may reach, where known.

    ``call`` is a CALL statement or a function reference. The answer is kept
    with the node.
    """
    return facts.answers(
        "callees", (call,), lambda: _resolve_callees(facts, routine, call)
    )


def list_call_sites(facts: ExportFacts, routine: Routine) -> list[CallSite]:
    """
    List the calls and references in the statements of a routine.

    They come in their order, each with what it may reach.
    """
    known = facts.call_sites.get(routine.qualified)
    if known is None:
        known = facts.call_sites[routine.qualified] = [
            CallSite(call, list_callees(facts, routine, call))
            for call in walk(
                routine.execution,
                (
                    Call_Stmt,
                    Part_Ref,
                    Function_Reference,
                    Structure_Constructor,
                ),
            )
            if kind_of(call) == "Call_Stmt"
            or kind_of(call.items[0])
            in {"Procedure_Designator", *FUNCTION_NAMES}
        ]
    return known


def list_called(facts: ExportFacts, name: str) -> list[str]:
    """
    List what a routine calls or references, by whatever call.

    The result is in the order of its statements, and empty for a name
    without statements of the sources.
    """
    routine = facts.analysis.routines.get(name)
    if routine is None or routine.execution is None:
        return []
    return [
        callee
        for site in list_call_sites(facts, routine)
        for callee in site.names
    ]


def _resolve_callees(
    facts: ExportFacts, routine: Routine, call: Base
) -> list[str]:
    """Work out what ``list_callees`` answers for a call."""
    analysis = facts.analysis
    designator = get_designator(call)
    if kind_of(designator) == "Procedure_Designator":
        return sorted(
            name
            for name, _first in find_bound_targets(
                facts,
                find_object_type(analysis, routine, designator.items[0]),
                str(designator.items[2]).lower(),
            )
            or ()
        )
    if kind_of(designator) not in FUNCTION_NAMES:
        return []
    if kind_of(call) == "Call_Stmt":
        try:
            return [
                find_called_procedure(analysis, routine.scope, call).qualified
            ]
        except CompilationError:
            pass
        given = list_given_routines(facts, routine, str(designator).lower())
        if given:
            return list(given)
    elif analysis._find_binding(routine.scope, designator) is not None:
        # An element of an array.
        return []
    return [
        name
        for name in analysis._list_candidates(routine.scope, designator)
        if not name.startswith("$")
    ]


def is_followable(analysis: SourceEffects, name: str) -> bool:
    """
    Tell whether the statements of a routine that selected code calls can be
    looked at where they stand.

    They can in a routine of a module or inside one, with statements, that may
    call the residency domain: one that is neither PURE nor ELEMENTAL.
    """
    routine = analysis.routines.get(name)
    if (
        routine is None
        or routine.execution is None
        or routine.source_kind == "external"
        or name.startswith("$")
    ):
        return False

    header = require_header(routine.scope.node)
    return not list_prefix_specs(header) & {"pure", "elemental"}
