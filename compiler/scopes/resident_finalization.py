"""Where Fortran may run a FINAL binding during a resident epoch."""

from collections.abc import Callable

from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import find_source_scope
from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.source_scopes import Scope
from compiler.frontend.syntax import (
    find_part,
    get_assignment_target,
    get_specifier,
    kind_of,
    list_children,
    require_part,
)
from compiler.resident.associations import Scopes
from compiler.resident.callees import (
    finalizes_at_call,
    finalizes_locals,
    has_implicit_intrinsic_type,
)
from compiler.resident.names import is_interoperable_pointer
from compiler.resident.routines import Declaration, normalize
from compiler.scopes.resident_calls import (
    DeclaredType,
    find_declared_type,
    list_call_sites,
    read_declared_type,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_syntax import LEAVING


def find_fallthrough(node: Base) -> Base:
    """Find the statement before which the routine finishes executing."""
    internal = find_part(node, "Internal_Subprogram_Part")
    if internal is not None:
        return list_children(internal)[0]
    return list_children(node)[-1]


def list_host_nodes(facts: ExportFacts, routine: Routine) -> tuple[Base, ...]:
    """Include fallthrough when it can run a finalizer."""
    nodes = tuple(list_children(routine.execution))
    if facts.finalizations:
        end = find_fallthrough(routine.scope.node)
        if id(end) in facts.finalizations:
            return (*nodes, end)
    return nodes


def _may_exit_block(node: Base) -> bool:
    """Include transfers that can bypass END BLOCK, even on an I/O error."""
    kind = kind_of(node)
    if kind in LEAVING or kind in {"Arithmetic_If_Stmt", "Alt_Return_Spec"}:
        return True
    if kind == "End_Block_Stmt":
        return True

    # Unlike a keyword argument named err, an I/O branch names a label.
    if not kind.endswith("_Spec") or len(list_children(node)) != 2:
        return False

    spec = get_specifier(node)
    return kind_of(spec.value) == "Label" and spec.keyword in (
        "ERR",
        "END",
        "EOR",
    )


def may_finalize(
    facts: ExportFacts, routine: Routine, destination: Base
) -> bool:
    """Can replacing or releasing this object run a FINAL binding?"""
    if find_part(destination, "Substring_Range") is not None:
        return False

    declared = find_declared_type(facts.analysis, routine, destination)
    if declared is None:
        scopes = facts.get_call_model().scopes[routine.qualified]
        return not has_implicit_intrinsic_type(destination, scopes)
    return may_run_final(facts.analysis, declared)


def may_run_final(
    analysis: SourceEffects,
    declared: DeclaredType,
    seen: frozenset[int] = frozenset(),
) -> bool:
    """
    Can finalizing an object of this declared type run a FINAL binding?

    It can where its type has one, or where its parent or a component that is
    no pointer can: Fortran finalizes those with the object. A type that the
    sources do not show may, but for ``c_ptr`` and ``c_funptr``.
    ``seen`` holds the types this check is already inside, by identity.
    """
    if declared.dtype.startswith("class"):
        return True
    if declared.name is None:
        # Parameterized types can contain finalizable components.
        return declared.dtype.startswith("type")

    schema = analysis.derived_types.resolve(declared.scope, declared.name)
    if schema is None:
        chain: list[Base] = []
        scope: Scope | None = declared.scope
        while scope is not None:
            chain.append(scope.node)
            scope = scope.parent
        origins = analysis.resolver.find_origins(chain, declared.name)
        return not is_interoperable_pointer(origins)
    if id(schema.node) in seen:
        # What a cycle reaches is checked where it starts.
        return False
    if schema.reason is not None or any(
        kind_of(item) in {"Final_Binding", "Include_Stmt"}
        for item in walk(schema.node)
    ):
        return True

    parts = [f"type({schema.parent})"] if schema.parent is not None else []
    parts += [
        normalize(member.dtype)
        for member in schema.members.values()
        if "pointer" not in member.flags
    ]
    return any(
        may_run_final(
            analysis,
            read_declared_type(schema.scope, part),
            seen | {id(schema.node)},
        )
        for part in parts
    )


def _check_declarations(
    facts: ExportFacts, scopes: Scopes, node: Base
) -> Callable[[Declaration], bool]:
    """
    Tell, for what a routine or one of its BLOCK constructs declares, whether
    finalizing it can run a FINAL binding (see ``may_run_final``).

    Without the scope of the sources, a BLOCK may give a type name another
    meaning, so any of its locals may.
    """
    routine = facts.analysis.routines.get(scopes.routine.qualified)
    if routine is None:
        if kind_of(node) == "Block_Construct":
            return lambda declared: True
        return lambda declared: (
            not scopes.names.has_trivial_finalization(declared)
        )

    scope = routine.scope
    if kind_of(node) == "Block_Construct":
        spec = find_part(node, "Specification_Part")
        if spec is None:
            return lambda declared: True
        scope = find_source_scope(facts.analysis, spec, scope)
    return lambda declared: may_run_final(
        facts.analysis, read_declared_type(scope, normalize(declared.dtype))
    )


def collect_finalizations(facts: ExportFacts) -> set[int]:
    """Find statements that must hand back data before implicit calls."""
    model = facts.get_call_model()
    if not model.routines.defines_final:
        return set()

    sites: set[int] = set()
    for scopes in model.scopes.values():
        routine = scopes.routine.node
        finalizes_on_exit = finalizes_locals(
            routine, scopes.names, _check_declarations(facts, scopes, routine)
        )
        if finalizes_on_exit:
            sites.add(id(find_fallthrough(routine)))

        for node in walk(find_part(routine, "Execution_Part")):
            if finalizes_on_exit and kind_of(node) == "Return_Stmt":
                sites.add(id(node))
            if kind_of(node) == "Block_Construct" and finalizes_locals(
                node, scopes.names, _check_declarations(facts, scopes, node)
            ):
                sites.update(
                    id(item) for item in walk(node) if _may_exit_block(item)
                )

    at_call = {
        name
        for name, scopes in model.scopes.items()
        if finalizes_at_call(
            scopes.routine.node,
            model.modules,
            hosts=scopes.routine.chain[1:],
            may_run_final=_check_declarations(
                facts, scopes, scopes.routine.node
            ),
        )
    }

    for body in facts.analysis.routines.values():
        for site in list_call_sites(facts, body):
            found = site.call.callees
            if not at_call.isdisjoint(site.list_source_targets()) or any(
                code.interface is not None
                and finalizes_at_call(code.interface, model.modules)
                for code in found.outside
            ):
                sites.add(id(site.node))
        for node in walk(body.execution):
            if kind_of(node) == "Assignment_Stmt":
                if may_finalize(facts, body, get_assignment_target(node)):
                    sites.add(id(node))
            elif kind_of(node) == "Deallocate_Stmt":
                objects = require_part(node, "Allocate_Object_List")
                if any(
                    may_finalize(facts, body, obj)
                    for obj in list_children(objects)
                ):
                    sites.add(id(node))
    return sites
