"""Callbacks that Outside code may run during registration or a later call."""

from collections.abc import Collection

from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_actuals
from compiler.frontend.changed_references import list_reassociated_objects
from compiler.frontend.component_bindings import find_source_scope
from compiler.frontend.source_effects import Routine, Scope
from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    get_actual_value,
    get_initial_target,
    get_label,
    get_parent,
    get_pointer_target,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_reference_parts,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
)
from compiler.resident.associations import Scopes
from compiler.resident.callees import (
    may_mean_intrinsic,
    read_outside_call,
    read_receiver_type_name,
    resolve_name_in,
)
from compiler.resident.names import VisibleNames, read_path
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import (
    find_declared_type,
    find_routine,
    list_call_sites,
    list_called,
    list_direct_sites,
    list_given_routines,
    list_scope_nodes,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import find_epoch_exits
from compiler.scopes.resident_syntax import DO_CONSTRUCT, REENTRANT


def _find_targets(
    facts: ExportFacts,
    scope: Scope,
    target: Base,
    routine: Routine,
) -> set[str]:
    """Keep known routines alongside the possibility of another target."""
    analysis = facts.analysis
    names = {
        name if find_routine(analysis, name) else REENTRANT
        for name in analysis._list_candidates(scope, target)
    }
    names.update(
        list_given_routines(facts, routine.qualified, str(target).lower())
    )
    return names or {REENTRANT}


def _collect_components(facts: ExportFacts) -> dict[str, set[str]]:
    """Collect all targets assigned to each pointer component by name."""
    model = facts.get_call_model()
    components: dict[str, set[str]] = {
        name: set() for name in model.routines.pointer_components
    }
    if not components:
        return {}

    for source_type in model.routines.types:
        for declaration in walk(source_type.derived.definition):
            if kind_of(declaration) != "Proc_Decl":
                continue
            target = get_initial_target(declaration)
            if kind_of(target) == "Name":
                component = str(require_part(declaration, "Name")).lower()
                components[component].update(
                    _read_named_callback(facts, source_type.lookup, target)
                    or {REENTRANT}
                )

    for scopes in model.scopes.values():
        for node in walk(find_part(scopes.routine.node, "Execution_Part")):
            if kind_of(node) != "Pointer_Assignment_Stmt":
                continue
            for obj in list_reassociated_objects(node):
                if kind_of(obj) != "Data_Pointer_Object":
                    continue
                component = str(list_reference_parts(obj)[-1]).lower()
                if component in components:
                    components[component].update(
                        _read_named_callback(
                            facts,
                            scopes.names.look_at(node),
                            get_pointer_target(node),
                        )
                        or {REENTRANT}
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

    # An internal routine can replace the object by host association
    # without taking it as an actual argument.
    internal = find_part(routine.scope.node, "Internal_Subprogram_Part")
    if any(
        kind_of(node) == "Name" and str(node).lower() == owner
        for node in walk(internal)
    ):
        return False

    # An assignment to the whole object or a call taking it can supply
    # another target.
    # Only accept direct, unconditional pointer assignments.
    assigned = False
    for node in walk(routine.execution):
        # A jump to a label or an alternate ENTRY can skip an assignment.
        if get_label(node) is not None or kind_of(node) == "Entry_Stmt":
            return False
        if node is value:
            # A later statement in a loop can change the next registration.
            return assigned and not any(
                kind_of(parent) in {DO_CONSTRUCT, "Block_Label_Do_Construct"}
                for parent in walk_ancestors(value)
            )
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


def _read_named_callback(
    facts: ExportFacts, lookup: VisibleNames, value: Base
) -> set[str]:
    """Resolve a callback in its lexical scope, including a submodule."""
    name = str(value).lower()
    given = resolve_name_in(name, lookup, facts.get_call_model().routines)
    if given is None:
        return set()
    targets = {target.routine for target in given.routines}
    if given.reason:
        targets.update(list_given_routines(facts, lookup.qualified, name))
        targets.add(REENTRANT)
    return targets


def _read_callback(
    facts: ExportFacts,
    scopes: Scopes,
    value: Base,
    components: dict[str, set[str]],
) -> set[str]:
    """Read a routine, a pointer component, or the address taken by C_FUNLOC."""
    analysis = facts.analysis
    value = unwrap_parentheses(value)
    kind = kind_of(value)
    routine = analysis.routines.get(scopes.routine.qualified)
    if kind in {"Name", "Part_Ref", "Data_Ref"}:
        # INTEGER, EXTERNAL :: f types a function, not a variable.
        if kind == "Name" and (
            targets := _read_named_callback(
                facts, scopes.names.look_at(value), value
            )
        ):
            return targets

        # A data component can share a name with a pointer to a routine
        # in an unrelated type.
        if routine is None:
            declared_name = read_receiver_type_name(value, value, scopes)
            if declared_name and may_mean_intrinsic(
                scopes.names.resolver,
                scopes.routine.list_scopes_at(value),
                declared_name,
                "c_funptr",
            ):
                return {REENTRANT}
            if (
                kind == "Data_Ref"
                and (path := read_path(value))
                and scopes.find_selected_declaration(path, value) is not None
            ):
                return set()
        else:
            declared = find_declared_type(analysis, routine, value)
            if declared is not None:
                if declared.name and may_mean_intrinsic(
                    analysis.resolver,
                    list_scope_nodes(declared.scope),
                    declared.name,
                    "c_funptr",
                ):
                    return {REENTRANT}
                return set()

            if kind == "Name":
                scope = find_source_scope(analysis, value, routine.scope)
                name = str(value).lower()
                if name in routine.arguments or name in facts.routine_pointers:
                    return _find_targets(facts, scope, value, routine)
                return {
                    target
                    for target in analysis._list_candidates(scope, value)
                    if find_routine(analysis, target)
                }

    if kind == "Data_Ref":
        component = str(list_reference_parts(value)[-1]).lower()
        if component in components:
            targets = components[component]
            if (
                targets
                and routine is not None
                and _is_set_locally(routine, value)
            ):
                return targets
            return targets | {REENTRANT}
    return _read_funloc(facts, scopes, value)


def _read_funloc(facts: ExportFacts, scopes: Scopes, value: Base) -> set[str]:
    """Collect known targets whose address C_FUNLOC takes."""
    if kind_of(value) not in {"Part_Ref", "Function_Reference"}:
        return set()
    model = facts.get_call_model()
    if not may_mean_intrinsic(
        model.modules.resolver,
        scopes.routine.list_scopes_at(value),
        get_reference_name(value),
        "c_funloc",
    ):
        return set()
    targets: set[str] = set()
    for item in list_actual_arguments(value):
        target = get_actual_value(item)
        targets.update(
            _read_named_callback(facts, scopes.names.look_at(value), target)
            or {REENTRANT}
        )
    return targets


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
) -> dict[int, set[str]]:
    """Each call of Outside code may run any callback handed to it."""
    components = _collect_components(facts)
    described: set[str] = set()
    other: set[str] = set()
    sites: dict[int, bool] = {}
    # The call model includes submodule bodies even though the export
    # cannot select or follow their Nests.
    model = facts.get_call_model()
    for name, scopes in model.scopes.items():
        routine = facts.analysis.routines.get(name)
        if routine is None and not any(
            kind_of(host) == "Submodule" for host in scopes.routine.hosts
        ):
            continue
        calls = (
            list_call_sites(facts, routine)
            if routine is not None
            else list_direct_sites(facts, name)
        )
        for site in calls:
            possible = site.call.callees.outside
            if not possible:
                continue
            sites[id(site.node)] = all(code.described for code in possible)
            for outside in possible:
                code = read_outside_call(outside, model.modules)
                pool = described if code.described else other
                for value, dummy in pair_actuals(
                    code.dummies, site.call.actuals
                ):
                    targets = _read_callback(facts, scopes, value, components)
                    if not targets and dummy in code.c_funptrs:
                        # An expression can choose among several addresses.
                        targets.add(REENTRANT)
                        for node in walk(value):
                            targets.update(_read_funloc(facts, scopes, node))
                    pool.update(targets)

    if not (described or other):
        return {}
    # Only callbacks supplied to described routines can run in their calls.
    limited = _protect_callbacks(facts, selected, described)
    all_targets = _protect_callbacks(facts, selected, described | other)
    return {
        site: limited if listed else all_targets
        for site, listed in sites.items()
    }
