"""Callbacks that Outside code may run during registration or a later call."""

from collections.abc import Collection, Mapping

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine
from compiler.frontend.syntax import (
    find_statement_of,
    get_actual_value,
    get_designator,
    get_parent,
    get_pointer_target,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_declared_names,
    list_reference_parts,
)
from compiler.resident.associations import list_reassociated_objects
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import (
    find_routine,
    list_call_sites,
    list_called,
    list_given_routines,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import find_epoch_exits
from compiler.scopes.resident_syntax import REENTRANT


def _find_targets(
    facts: ExportFacts, routine: Routine, target: Base
) -> set[str]:
    """Keep known routines alongside the possibility of another target."""
    analysis = facts.analysis
    names = {
        name if find_routine(analysis, name) else REENTRANT
        for name in analysis._list_candidates(routine.scope, target)
    }
    names.update(list_given_routines(facts, routine, str(target).lower()))
    return names or {REENTRANT}


def _collect_components(facts: ExportFacts) -> dict[str, set[str]]:
    """Collect all targets assigned to each pointer component by name."""
    analysis = facts.analysis
    components: dict[str, set[str]] = {
        name: set()
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for node in walk(scope.node)
        if kind_of(node) == "Proc_Component_Def_Stmt"
        for name in list_declared_names(node)
    }
    if not components:
        return {}

    for routine in analysis.routines.values():
        for node in walk(routine.execution):
            if kind_of(node) != "Pointer_Assignment_Stmt":
                continue
            for obj in list_reassociated_objects(node):
                if kind_of(obj) != "Data_Pointer_Object":
                    continue
                component = str(list_reference_parts(obj)[-1]).lower()
                if component in components:
                    components[component].update(
                        _find_targets(facts, routine, get_pointer_target(node))
                    )
    return components


def _is_set_locally(routine: Routine, value: Base) -> bool:
    """Prove that a local object's component has a direct pointer assignment."""
    parts = list_reference_parts(value)
    if len(parts) != 2 or kind_of(parts[0]) != "Name":
        return False

    owner = str(parts[0]).lower()
    binding = routine.scope.bindings.get(owner)
    if (
        binding is None
        or owner in routine.arguments
        or binding.attributes & {"pointer", "target"}
    ):
        return False

    # An assignment to the whole object or a call taking it can supply
    # another target.
    # Only accept direct, unconditional pointer assignments.
    assigned = False
    for node in walk(routine.execution):
        if node is value:
            return assigned
        if kind_of(node) != "Name" or str(node).lower() != owner:
            continue
        obj = get_parent(node)
        if kind_of(obj) != "Data_Pointer_Object":
            return False
        statement = find_statement_of(node)
        if (
            get_parent(statement) is not routine.execution
            or str(obj).lower() != str(value).lower()
        ):
            return False
        assigned = True
    return False


def _read_callback(
    facts: ExportFacts,
    routine: Routine,
    value: Base,
    components: dict[str, set[str]],
) -> set[str]:
    """Read a routine, a pointer component, or the address taken by C_FUNLOC."""
    analysis = facts.analysis
    kind = kind_of(value)
    if kind == "Name":
        name = str(value).lower()
        binding = analysis._find_binding(routine.scope, value)
        if binding is not None:
            if binding.dtype.replace(" ", "").lower() == "type(c_funptr)":
                return {REENTRANT}
            return set()
        if name in routine.arguments or name in facts.routine_pointers:
            return _find_targets(facts, routine, value)
        return {
            target
            for target in analysis._list_candidates(routine.scope, value)
            if find_routine(analysis, target)
        }

    if kind == "Data_Ref":
        component = str(list_reference_parts(value)[-1]).lower()
        if component in components:
            targets = components[component]
            if targets and _is_set_locally(routine, value):
                return targets
            return targets | {REENTRANT}
    if (
        kind in {"Part_Ref", "Function_Reference"}
        and get_reference_name(value) == "c_funloc"
    ):
        return {
            name
            for item in list_actual_arguments(value)
            for name in _find_targets(facts, routine, get_actual_value(item))
        }
    return set()


def _protect_callbacks(
    facts: ExportFacts, selected: Collection[str], callbacks: set[str]
) -> set[str]:
    """Keep an ordinary epoch only for known callbacks with no Entry or exit."""
    names = callbacks - {REENTRANT}
    reached = compute_closure(names, lambda name: list_called(facts, name))
    if (
        not names.issubset(facts.analysis.routines)
        or not set(selected).isdisjoint(reached)
        or find_epoch_exits(facts, names, {})
    ):
        return callbacks | {REENTRANT}
    return callbacks


def collect_callbacks(
    facts: ExportFacts,
    selected: Collection[str],
    outside_calls: Mapping[str, bool],
) -> dict[int, set[str]]:
    """Each call of Outside code may run any callback handed to it."""
    if not outside_calls:
        return {}
    components = _collect_components(facts)
    described: set[str] = set()
    other: set[str] = set()
    sites: dict[int, bool] = {}
    analysis = facts.analysis
    for routine in analysis.routines.values():
        if routine.execution is None:
            continue
        for call, names in list_call_sites(facts, routine):
            listed = outside_calls.get(get_reference_name(call))
            if listed is None:
                continue
            if names and all(find_routine(analysis, name) for name in names):
                continue
            if (
                kind_of(call) != "Call_Stmt"
                and analysis._find_binding(routine.scope, get_designator(call))
                is not None
            ):
                continue
            sites[id(call)] = listed
            for actual in list_actual_arguments(call):
                targets = _read_callback(
                    facts, routine, get_actual_value(actual), components
                )
                (described if listed else other).update(targets)

    if not (described or other):
        return {}
    # Only callbacks supplied to described routines can run in their calls.
    limited = _protect_callbacks(facts, selected, described)
    all_targets = _protect_callbacks(facts, selected, described | other)
    return {
        site: limited if listed else all_targets
        for site, listed in sites.items()
    }
